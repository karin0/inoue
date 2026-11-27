import asyncio
import ipaddress
import json
import os
import shlex
import time
import uuid

from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict
from urllib.parse import urlsplit

from claude_agent_sdk import HookMatcher, tool

from inoue.env import AI_ENV, ME_LOWER
from inoue.log import log
from inoue.text import tilde

from . import tool_socket

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from contextlib import AbstractAsyncContextManager

    from claude_agent_sdk import (
        HookContext,
        HookInput,
        HookJSONOutput,
        SdkMcpTool,
    )
    from mcp.server import Server

SERVER = 'host'
TOOLS = (f'mcp__{SERVER}__shell',)
# Claude Code's own tools that write files, which a turn may use only when it
# allows the shell, since the shell can write them too.
FILE_TOOLS = ('Write', 'Edit')

DEFAULT_SECS = 30
MAX_SECS = 600
# inoue waits this much longer than the scope may run, and as long for
# systemctl.
GRACE_SECS = 10
KEEP_BYTES = 15_000
ASK_BYTES = 1 << 20
# `systemctl stop` exits with this when the scope already ended.
NOT_LOADED = 5
# How long the web fetch hook waits for the addresses of a host.
RESOLVE_SECS = 10


class ShellArgs(TypedDict):
    command: str
    timeout: NotRequired[int]


class Output:
    '''The first and the last `keep` bytes of a stream, and how many bytes
    between them were dropped.'''

    __slots__ = ('keep', 'head', 'tail', 'dropped')

    def __init__(self, keep: int = KEEP_BYTES):
        self.keep = keep
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, data: bytes):
        if (room := self.keep - len(self.head)) > 0:
            self.head += data[:room]
            data = data[room:]
        self.tail += data
        if (over := len(self.tail) - self.keep) > 0:
            del self.tail[:over]
            self.dropped += over

    def text(self) -> str:
        cut = f'\n[{self.dropped} bytes omitted]\n' if self.dropped else ''
        return self.head.decode(errors='replace') + cut + self.tail.decode(errors='replace')


def scope_argv(unit: str, secs: int, command: str) -> list[str]:
    # The scope's cgroup holds every process the command starts, so systemd
    # kills them all after `secs` even when inoue has crashed.
    return [
        'systemd-run',
        '--user',
        '--scope',
        '--collect',
        '--quiet',
        '--expand-environment=no',
        f'--property=RuntimeMaxSec={secs}',
        f'--unit={unit}',
        '--',
        'bash',
        '-c',
        command,
    ]


async def stop_scope(unit: str):
    proc = await asyncio.create_subprocess_exec(
        'systemctl',
        '--user',
        'stop',
        f'{unit}.scope',
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(GRACE_SECS):
            _, err = await proc.communicate()
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    if proc.returncode not in (0, NOT_LOADED):
        log.warning('shell: stop %s: %s', unit, err.decode(errors='replace').strip())


async def _read(stream: asyncio.StreamReader, out: Output):
    while chunk := await stream.read(1 << 16):
        out.add(chunk)


async def _scoped(
    command: str,
    secs: int,
    cwd: str,
    env: Mapping[str, str],
    input: bytes | None,
    out: Output,
    err: Output | None,
) -> int:
    '''Runs `command` with `input` as its stdin until its shell exits, and then
    stops every process it left behind. Its stdout goes to `out`, and its stderr
    goes to `err`, or to `out` without `err`. Returns its exit status.'''
    unit = f'{ME_LOWER}-shell-{uuid.uuid4()}'
    proc = await asyncio.create_subprocess_exec(
        *scope_argv(unit, secs, command),
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL if input is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if err is None else asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    readers = [_read(proc.stdout, out)]
    if err is not None:
        assert proc.stderr is not None
        readers.append(_read(proc.stderr, err))
    reader = asyncio.gather(*readers)
    if input is not None:
        assert proc.stdin is not None
        proc.stdin.write(input)
        proc.stdin.close()
    try:
        async with asyncio.timeout(secs + GRACE_SECS):
            return await proc.wait()
    finally:
        try:
            await stop_scope(unit)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            try:
                async with asyncio.timeout(GRACE_SECS):
                    await reader
            except TimeoutError:
                log.warning('shell: %s: output still open', unit)


def status(code: int) -> str:
    return f'exit status {code}' if code >= 0 else f'killed by signal {-code}'


async def run(command: str, secs: int, cwd: str, env: Mapping[str, str]) -> str:
    '''Runs `command` until its shell exits, and then stops every process it
    left behind. Returns its output, its status and the seconds that it took.'''
    out = Output()
    t0 = time.monotonic()
    code = await _scoped(command, secs, cwd, env, None, out, None)
    return f'{out.text()}\n[{status(code)}, {time.monotonic() - t0:.1f}s]'


def _reaching(env: Mapping[str, str], directory: str) -> dict[str, str]:
    '''`env` with `directory` at the start of its `PATH`.'''
    return {**env, 'PATH': f'{directory}{os.pathsep}{env["PATH"]}'}


async def ask(
    executable: str, query: object, secs: int, tools: AbstractAsyncContextManager[str]
) -> dict[str, object]:
    '''Runs the file `executable` in its directory like `run` with the JSON of
    `query` as its stdin, and returns the JSON object that it prints. The
    `PATH` of the file starts with the directory that `tools` yields, which
    holds `tool_socket.COMMAND`.'''
    # A JSON text with a part cut out cannot be read, so the whole output is
    # kept up to `ASK_BYTES`.
    out, err = Output(ASK_BYTES // 2), Output()
    async with tools as directory:
        code = await _scoped(
            shlex.quote(executable),
            secs,
            os.path.dirname(executable),
            _reaching({**os.environ, **AI_ENV}, directory),
            json.dumps(query, ensure_ascii=False).encode(),
            out,
            err,
        )
    if code != 0:
        raise ValueError(f'{status(code)}\n{err.text()}')
    if out.dropped:
        raise ValueError(f'The output is over {ASK_BYTES} bytes.')
    match json.loads(out.text()):
        case dict() as output:
            return output
    raise ValueError(f'Invalid output: {out.text()}')


def host_file(cwd: str, name: str, who: str, *, allowed: bool) -> Path:
    '''The file `name` of the host for the tool call that `who` describes,
    which lies in `cwd` unless the turn is `allowed` the shell.'''
    path = Path(cwd, Path(name).expanduser())
    if not (allowed or path.resolve().is_relative_to(Path(cwd).resolve())):
        log.warning('%s: refused: %s', who, path)
        raise ValueError('This turn sends only a file in your working directory.')
    if not path.is_file():
        raise ValueError(f'No file at {tilde(path)}.')
    return path


def executable(cwd: str, name: str, who: str, *, allowed: bool) -> str:
    '''The executable file `name`, which the bot runs later, outside the turn,
    like a shell command.'''
    if not allowed:
        log.warning('%s: refused: on_request %s', who, name)
        raise ValueError('The owner did not allow shell commands in this turn.')
    path = os.path.abspath(Path(cwd, Path(name).expanduser()))
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise ValueError(f'No executable file at {tilde(path)}.')
    return path


def _result(text: str, *, error: bool = False) -> dict[str, Any]:
    return {'content': [{'type': 'text', 'text': text}], 'is_error': error}


def shell_tool(
    cwd: str,
    chat_id: int,
    session_id: str,
    agent: Callable[[], str] | None,
    allowed: Callable[[], bool],
    reached: Callable[[ShellArgs], Awaitable[None]],
    tools: Server[Any],
    calls: list[str],
    note: str,
) -> SdkMcpTool[ShellArgs]:
    '''The shell tool, whose commands find the id of their agent, which may change
    between commands, through `agent`, and call the tools of `tools`. `calls`
    gets a line for each call, which `calls_hook` reports, and `note` ends the
    description with what differs in the calls of a command.'''
    base = {**os.environ, **AI_ENV, 'INOUE_SESSION_ID': session_id}

    @tool(
        'shell',
        f'Run a bash command on the host in a new shell in {tilde(cwd)}, with stdin closed, '
        'and return its stdout and stderr. The turn waits for the command, which is killed after '
        f'`timeout` seconds, {DEFAULT_SECS} by default and at most {MAX_SECS}, and every '
        'process it leaves behind is killed when it exits. '
        f'`{tool_socket.COMMAND} <tool>` in the command calls your `mcp__{tools.name}__<tool>` '
        f'tool.{note}',
        ShellArgs,
    )
    async def shell(args: ShellArgs) -> dict[str, Any]:
        command = args['command']
        if not allowed():
            # The prompt tells the model whether the turn allows the shell.
            log.warning('shell: %d: refused: %s', chat_id, command)
            return _result('The owner did not allow shell commands in this turn.', error=True)
        secs = args.get('timeout', DEFAULT_SECS)
        if not 0 < secs <= MAX_SECS:
            return _result(f'timeout must be between 1 and {MAX_SECS}.', error=True)
        env = base if agent is None else {**base, 'INOUE_AGENT_ID': agent()}
        made: list[str] = []
        await reached(args)
        async with tool_socket.serving(tools, made.append) as directory:
            out = await run(command, secs, cwd, _reaching(env, directory))
        calls.extend(made)
        shown = '\n'.join((out, *made))
        log.info('shell: %d: %s\n%s', chat_id, command, shown)
        return _result(out)

    return shell


def calls_hook(calls: list[str]) -> HookMatcher:
    '''The hook that moves `calls` to the transcript after a command of the shell
    tool. The CLI writes the `systemMessage` of the hook to the transcript as an
    attachment and leaves it out of the context, so the transcript tool finds
    the calls of a command while the model reads only what the command printed.'''

    async def report(
        _input: HookInput, _tool_use_id: str | None, _context: HookContext
    ) -> HookJSONOutput:
        if not calls:
            return {}
        out = Output()
        out.add('\n'.join(calls).encode())
        calls.clear()
        return {'systemMessage': out.text()}

    return HookMatcher(matcher=TOOLS[0], hooks=[report])


def file_hook(cwd: str, chat_id: int, allowed: Callable[[], bool]) -> HookMatcher:
    '''Decides the paths of the file tools, which `--add-dir /` lets reach every
    path. A turn that allows the shell reaches every path, and another turn only
    reads in the working directory.'''
    root = Path(cwd).resolve()
    roots = (Path(os.path.abspath(cwd)), root)

    def within(path: str) -> bool:
        # Read takes only an absolute path. Its own form keeps out the paths
        # under /proc/self, which this process would resolve to its own files,
        # and resolving it keeps out the symlinks that lead elsewhere.
        p = Path(path)
        return (
            p.is_absolute()
            and any(Path(os.path.normpath(p)).is_relative_to(r) for r in roots)
            and p.resolve().is_relative_to(root)
        )

    async def gate(
        input: HookInput, _tool_use_id: str | None, _context: HookContext
    ) -> HookJSONOutput:
        assert input['hook_event_name'] == 'PreToolUse'
        name, path = input['tool_name'], input['tool_input']['file_path']
        inside = name == 'Read' and within(path)
        if inside or allowed():
            if not inside:
                log.info('%s: %d: %s', name, chat_id, path)
            return {
                'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'allow'}
            }
        log.warning('%s: %d: refused: %s', name, chat_id, path)
        action = (
            'reading files outside your working directory' if name == 'Read' else 'writing files'
        )
        return {
            'hookSpecificOutput': {
                'hookEventName': 'PreToolUse',
                'permissionDecision': 'deny',
                'permissionDecisionReason': f'The owner did not allow {action} in this turn.',
            }
        }

    return HookMatcher(matcher='|'.join(('Read', *FILE_TOOLS)), hooks=[gate])


async def _private(url: str) -> str | None:
    '''Why `url` may lead to this machine or its local network: its host has
    an address that is not public, or none that this hook could find.'''
    # The CLI parses a URL as a browser does, which reads `\` in an http URL as
    # `/`, while `urlsplit` would take the host from after an `@` behind it.
    if not (host := urlsplit(url.replace('\\', '/')).hostname):
        return 'no host'
    try:
        async with asyncio.timeout(RESOLVE_SECS):
            infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except (OSError, TimeoutError) as e:
        return repr(e)
    for *_, address in infos:
        # An IPv6 address may carry its zone after `%`.
        if not ipaddress.ip_address(str(address[0]).partition('%')[0]).is_global:
            return str(address[0])
    return None


def fetch_hook(chat_id: int, allowed: Callable[[], bool]) -> HookMatcher:
    '''Refuses a web fetch of a host with an address that is not public in a
    turn that does not allow the shell, since the CLI fetches from this machine,
    which reaches its loopback and its local network. A redirect to another
    host comes back to Claude, whose fetch of it passes this hook again, except
    one that only adds or drops `www.`, which the CLI follows itself. A host
    that such a redirect leads to, or whose address changes after this hook
    resolves it, as in DNS rebinding, still passes.'''

    async def gate(
        input: HookInput, _tool_use_id: str | None, _context: HookContext
    ) -> HookJSONOutput:
        assert input['hook_event_name'] == 'PreToolUse'
        url = input['tool_input']['url']
        if allowed() or (why := await _private(url)) is None:
            return {}
        log.warning('WebFetch: %d: refused: %s: %s', chat_id, url, why)
        return {
            'hookSpecificOutput': {
                'hookEventName': 'PreToolUse',
                'permissionDecision': 'deny',
                'permissionDecisionReason': f'Fetching {url} is not allowed in this turn.',
            }
        }

    return HookMatcher(matcher='WebFetch', hooks=[gate])
