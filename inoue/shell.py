import asyncio
import sys
import time
import uuid

from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from claude_agent_sdk import create_sdk_mcp_server, tool
from telegram.constants import MessageLimit

from bot import UPLOAD_LIMIT

from .env import ME_LOWER
from .log import log
from .text import tilde

if TYPE_CHECKING:
    from collections.abc import Callable

    from claude_agent_sdk import McpSdkServerConfig, SdkMcpTool

SERVER = 'host'
TOOLS = (f'mcp__{SERVER}__shell', f'mcp__{SERVER}__send')

DEFAULT_SECS = 30
MAX_SECS = 600
# inoue waits this much longer than the scope may run, and as long for
# systemctl.
GRACE_SECS = 10
KEEP_BYTES = 15_000
# `systemctl stop` exits with this when the scope already ended.
NOT_LOADED = 5


class ShellArgs(TypedDict):
    command: str
    timeout: NotRequired[int]


class SendArgs(TypedDict):
    path: str


class Output:
    '''The first and the last `KEEP_BYTES` of a stream, and how many bytes
    between them were dropped.'''

    __slots__ = ('head', 'tail', 'dropped')

    def __init__(self):
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, data: bytes):
        if (room := KEEP_BYTES - len(self.head)) > 0:
            self.head += data[:room]
            data = data[room:]
        self.tail += data
        if (over := len(self.tail) - KEEP_BYTES) > 0:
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


async def run(command: str, secs: int, cwd: str) -> str:
    '''Runs `command` until its shell exits, and then stops every process it
    left behind.'''
    unit = f'{ME_LOWER}-shell-{uuid.uuid4()}'
    proc = await asyncio.create_subprocess_exec(
        *scope_argv(unit, secs, command),
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    out = Output()
    reader = asyncio.create_task(_read(proc.stdout, out))
    try:
        async with asyncio.timeout(secs + GRACE_SECS):
            code = await proc.wait()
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
    status = f'exit status {code}' if code >= 0 else f'killed by signal {-code}'
    return f'{out.text()}\n[{status}]'


def _result(text: str, *, error: bool = False) -> dict[str, Any]:
    return {'content': [{'type': 'text', 'text': text}], 'is_error': error}


def shell_tool(cwd: str, chat_id: int, allowed: Callable[[], bool]) -> SdkMcpTool[ShellArgs]:
    @tool(
        'shell',
        'Run a bash command on the host in your working directory, with stdin closed, and '
        'return its stdout and stderr. The turn waits for the command, which is killed after '
        f'`timeout` seconds, {DEFAULT_SECS} by default and at most {MAX_SECS}, and every '
        f'process it leaves behind is killed when it exits. {tilde(sys.executable)} is the '
        'interpreter running this bot, with its packages such as Pillow, NumPy and yt-dlp. '
        'Install nothing into it.',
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
        t0 = time.monotonic()
        out = await run(command, secs, cwd)
        log.info('shell: %d: %s (%.1fs)\n%s', chat_id, command, time.monotonic() - t0, out)
        return _result(out)

    return shell


def send_tool(
    cwd: str, chat_id: int, allowed: Callable[[], bool], attach: Callable[[Path], bool]
) -> SdkMcpTool[SendArgs]:
    root = Path(cwd).resolve()

    @tool(
        'send',
        'Send a file on the host with your answer, by its path, absolute or relative to your '
        'working directory, where the file must lie in a turn without the shell. The answer '
        f'becomes the caption of the file, which holds at most {MessageLimit.CAPTION_LENGTH} '
        'characters, and a turn sends at most one file.',
        SendArgs,
    )
    async def send(args: SendArgs) -> dict[str, Any]:
        path = Path(cwd, Path(args['path']).expanduser())
        if not (allowed() or path.resolve().is_relative_to(root)):
            log.warning('send: %d: refused: %s', chat_id, path)
            return _result('This turn sends only a file in your working directory.', error=True)
        if not path.is_file():
            return _result(f'No file at {tilde(path)}.', error=True)
        if (size := path.stat().st_size) > UPLOAD_LIMIT:
            return _result(
                f'The file has {size} bytes, over the limit of {UPLOAD_LIMIT}.', error=True
            )
        if not attach(path):
            return _result('This turn already sends a file.', error=True)
        log.info('send: %d: %s', chat_id, path)
        return _result(f'{tilde(path)} will be sent with the answer.')

    return send


def server(
    cwd: str, chat_id: int, allowed: Callable[[], bool], attach: Callable[[Path], bool]
) -> McpSdkServerConfig:
    '''The tools of a session that runs in `cwd`, which their descriptions call
    its working directory.'''
    return create_sdk_mcp_server(
        SERVER, tools=[shell_tool(cwd, chat_id, allowed), send_tool(cwd, chat_id, allowed, attach)]
    )
