import asyncio
import contextlib
import os
import re

from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast
from unittest.mock import MagicMock

import pytest

from claude_agent_sdk import create_sdk_mcp_server, tool

from inoue.ai import shell, tool_socket
from inoue.ai.chat_tools import image
from inoue.env import ME_LOWER
from inoue.text import tilde

if TYPE_CHECKING:
    from claude_agent_sdk import HookContext, HookInput, HookJSONOutput, SdkMcpTool
    from mcp.server import Server


async def free(_args: shell.ShellArgs):
    '''Runs a command of the shell tool at once.'''


def untimed(text: str) -> str:
    '''`text` without the seconds that its command took.'''
    text, n = re.subn(r', \d+\.\ds\]\Z', ']', text)
    assert n == 1
    return text


class EchoArgs(TypedDict):
    text: NotRequired[str]


def server(*tools: SdkMcpTool[Any]) -> Server[Any]:
    return create_sdk_mcp_server('telegram', tools=list(tools))['instance']


# CI has no systemd user instance, so the command runs without a scope and the
# test records which scopes inoue stops.


@pytest.fixture
def stopped(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    stopped: list[str] = []

    async def stop(unit: str):
        stopped.append(unit)

    monkeypatch.setattr(shell, 'scope_argv', lambda _unit, _secs, command: ['bash', '-c', command])
    monkeypatch.setattr(shell, 'stop_scope', stop)
    return stopped


async def test_the_output_merges_both_streams_and_ends_with_the_status(stopped: list[str]):
    out = await shell.run('echo out; echo err >&2; exit 3', 5, '/', os.environ)
    assert untimed(out) == 'out\nerr\n\n[exit status 3]'
    assert len(stopped) == 1


async def test_a_long_output_keeps_its_head_and_tail(stopped: list[str]):
    n = shell.KEEP_BYTES
    out = await shell.run(
        f'printf a%.0s $(seq {n}); printf b%.0s $(seq {n + 7}); printf c', 5, '/', os.environ
    )
    head, tail = out.split('\n[8 bytes omitted]\n')
    assert head == 'a' * n
    assert untimed(tail) == 'b' * (n - 1) + 'c\n[exit status 0]'


def printing(tmp_path: Path, size: int) -> str:
    '''An executable that prints a JSON object of about `size` bytes.'''
    file = tmp_path / 'handler'
    file.write_text(
        f'''#!/bin/sh\nprintf '{{"result": "'; head -c {size} /dev/zero | tr '\\0' a\n'''
        '''printf '"}'\n'''
    )
    file.chmod(0o755)
    return str(file)


async def test_an_asked_executable_prints_more_than_a_command_shows(
    stopped: list[str], tmp_path: Path
):
    size = 3 * shell.KEEP_BYTES
    assert await shell.ask(printing(tmp_path, size), {}, 5, contextlib.nullcontext('/tools')) == {
        'result': 'a' * size
    }


async def test_an_asked_executable_fails_on_an_output_over_the_limit(
    stopped: list[str], tmp_path: Path
):
    with pytest.raises(ValueError, match=f'The output is over {shell.ASK_BYTES} bytes.'):
        await shell.ask(
            printing(tmp_path, shell.ASK_BYTES), {}, 5, contextlib.nullcontext('/tools')
        )


def asking(tmp_path: Path, script: str) -> str:
    '''An executable that runs the shell `script`.'''
    file = tmp_path / 'handler'
    file.write_text(f'#!/bin/sh\n{script}\n')
    file.chmod(0o755)
    return str(file)


async def test_an_asked_executable_calls_the_tools_that_serve_it(
    stopped: list[str], tmp_path: Path
):
    calls: list[str] = []
    script = '''printf '{"result": "%s"}' "$(inoue echo '{"text": "a"}')"'''
    tools = tool_socket.serving(server(echo), calls.append)
    assert await shell.ask(asking(tmp_path, script), {}, 5, tools) == {'result': 'got a'}
    assert calls == ['[inoue echo {"text": "a"}: "got a"]']


async def test_an_asked_executable_that_fails_raises_its_status_and_stderr(
    stopped: list[str], tmp_path: Path
):
    tools = tool_socket.serving(server(echo), lambda _line: None)
    with pytest.raises(ValueError, match='exit status 3\nboom'):
        await shell.ask(asking(tmp_path, 'echo boom >&2; exit 3'), {}, 5, tools)


async def test_a_hung_command_times_out_and_is_stopped(
    monkeypatch: pytest.MonkeyPatch, stopped: list[str]
):
    monkeypatch.setattr(shell, 'GRACE_SECS', 0.1)
    with pytest.raises(TimeoutError):
        await shell.run('exec sleep 30', 0, '/', os.environ)
    assert len(stopped) == 1


async def test_a_cancelled_turn_stops_the_command(stopped: list[str]):
    task = asyncio.create_task(shell.run('exec sleep 30', 5, '/', os.environ))
    await asyncio.sleep(0.2)
    task.cancel()
    async with asyncio.timeout(2):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(stopped) == 1


def test_the_scope_keeps_dollar_signs_for_bash():
    argv = shell.scope_argv('u', 5, 'echo $HOME')
    assert '--expand-environment=no' in argv
    assert argv[-3:] == ['bash', '-c', 'echo $HOME']


async def test_the_tool_refuses_a_turn_without_the_shell_and_logs_every_call(
    stopped: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    allowed = False
    tool = shell.shell_tool(str(tmp_path), 42, 'sid', None, lambda: allowed, free, server(), [], '')
    refused = await tool.handler({'command': 'touch x'})
    assert refused['is_error']
    assert not (tmp_path / 'x').exists()

    allowed = True
    assert not (await tool.handler({'command': 'touch x; echo done'}))['is_error']
    assert (tmp_path / 'x').exists()
    assert len(stopped) == 1
    refusal, run = [r for r in caplog.records if r.getMessage().startswith('shell: 42:')]
    assert (refusal.levelname, run.levelname) == ('WARNING', 'INFO')
    assert 'touch x; echo done' in run.getMessage()
    assert untimed(run.getMessage()).endswith('done\n\n[exit status 0]')


async def test_each_command_starts_in_the_directory_that_the_tool_names(tmp_path: Path):
    (tmp_path / 'a').mkdir()
    tool = shell.shell_tool(str(tmp_path), 42, 'sid', None, lambda: True, free, server(), [], '')
    assert f'in a new shell in {tilde(str(tmp_path))},' in tool.description
    await tool.handler({'command': 'cd a'})
    result = await tool.handler({'command': 'pwd'})
    assert result['content'][0]['text'].startswith(f'{tmp_path}\n')


@pytest.mark.parametrize('secs', [0, shell.MAX_SECS + 1])
async def test_the_tool_rejects_a_timeout_out_of_range(stopped: list[str], secs: int):
    tool = shell.shell_tool('/', 42, 'sid', None, lambda: True, free, server(), [], '')
    assert (await tool.handler({'command': 'true', 'timeout': secs}))['is_error']
    assert stopped == []


async def test_a_command_sees_the_ids_of_its_session_and_its_agent_at_its_start_and_the_ai_env(
    monkeypatch: pytest.MonkeyPatch, stopped: list[str]
):
    monkeypatch.setattr(shell, 'AI_ENV', {'GIT_CONFIG_GLOBAL': '/app/gitconfig'})
    ids = iter(('topic-7', 'claw'))
    tool = shell.shell_tool('/', 42, 'sid', lambda: next(ids), lambda: True, free, server(), [], '')
    bare = shell.shell_tool('/', 42, 'sid', None, lambda: True, free, server(), [], '')
    command = 'echo "$INOUE_SESSION_ID ${INOUE_AGENT_ID-unset} $GIT_CONFIG_GLOBAL"'
    for t, shown in ((tool, 'topic-7'), (tool, 'claw'), (bare, 'unset')):
        out = await t.handler({'command': command})
        assert (
            untimed(out['content'][0]['text']) == f'sid {shown} /app/gitconfig\n\n[exit status 0]'
        )


def calling(*tools: SdkMcpTool[Any], calls: list[str] | None = None) -> SdkMcpTool[shell.ShellArgs]:
    made: list[str] = [] if calls is None else calls
    return shell.shell_tool(
        '/', 42, 'sid', None, lambda: True, free, server(*tools), made, ' Note.'
    )


async def reported(calls: list[str]) -> str | None:
    '''The text that the hook of `calls` writes to the transcript.'''
    [report] = shell.calls_hook(calls).hooks
    out = await report(cast('HookInput', {}), None, cast('HookContext', {}))
    return cast('dict[str, str]', out).get('systemMessage')


async def output(tool: SdkMcpTool[shell.ShellArgs], command: str) -> str:
    return untimed((await tool.handler({'command': command}))['content'][0]['text'])


@tool('echo', 'Echo.', EchoArgs)
async def echo(args: EchoArgs) -> dict[str, Any]:
    if (text := args.get('text')) == 'bad':
        raise ValueError('The text is bad.')
    return {'content': [{'type': 'text', 'text': f'got {text}'}]}


async def test_a_command_calls_a_tool_with_the_arguments_on_its_stdin(
    stopped: list[str], caplog: pytest.LogCaptureFixture
):
    caplog.set_level('INFO', logger=ME_LOWER)
    calls: list[str] = []
    shown = await output(
        calling(echo, calls=calls),
        '''echo '{"text": "喵"}' | inoue echo | tr a-z A-Z; inoue echo''',
    )
    assert shown == 'GOT 喵\ngot None\n\n[exit status 0]'
    lines = '[inoue echo {"text": "喵"}: "got 喵"]\n[inoue echo {}: "got None"]'
    assert caplog.messages[-1].endswith(f'\n{lines}')
    # The hook moves the calls to the transcript once.
    assert await reported(calls) == lines
    assert await reported(calls) is None


def test_the_hook_of_the_calls_runs_only_after_the_shell_tool():
    matcher = shell.calls_hook([]).matcher or ''
    assert re.fullmatch(matcher, 'mcp__host__shell')
    assert not re.fullmatch(matcher, 'mcp__telegram__chat')


async def test_the_hook_cuts_the_arguments_and_the_result_of_a_call(stopped: list[str]):
    n = tool_socket.SHOWN_CHARS
    text = 'a' * (n + 50)
    calls: list[str] = []
    command = f'''echo '{{"text": "{text}"}}' | inoue echo >/dev/null'''
    assert await output(calling(echo, calls=calls), command) == '\n[exit status 0]'
    arguments, result = f'{{"text": "{text}"}}'[:n], f'"got {text}"'[:n]
    assert calls == [f'[inoue echo {arguments}…: {result}…]']


async def test_the_output_ends_with_the_seconds_that_the_command_took(stopped: list[str]):
    out = await shell.run('sleep 0.3', 5, '/', os.environ)
    assert re.fullmatch(r'\n\[exit status 0, 0\.[3-9]s\]', out)


async def test_a_command_passes_the_arguments_of_a_call_on_its_command_line(stopped: list[str]):
    calls: list[str] = []
    shown = await output(
        calling(echo, calls=calls), '''echo ignored | inoue echo '{"text": "喵"}' '''
    )
    assert shown == 'got 喵\n\n[exit status 0]'
    assert calls == ['[inoue echo {"text": "喵"}: "got 喵"]']


async def test_the_command_describes_its_usage(stopped: list[str]):
    calls: list[str] = []
    tool = calling(echo, calls=calls)
    assert (
        '`inoue <tool>` in the command calls your `mcp__telegram__<tool>` tool. Note.'
        in tool.description
    )
    shown = await output(tool, 'inoue --help')
    assert shown.startswith('usage: inoue [-h] tool [arguments]\n')
    assert 'read from stdin by default' in shown
    assert 'usage: inoue [-h] tool' in await output(tool, 'inoue echo {} {} 2>&1')
    assert calls == []


async def test_a_failed_call_prints_to_stderr_and_exits_with_1(stopped: list[str]):
    calls: list[str] = []
    tool = calling(echo, calls=calls)
    for arguments, error in (
        ('{"text": "bad"}', 'The text is bad.'),
        ('{"text": 1}', "Input validation error: 1 is not of type 'string'"),
        ('[]', 'The arguments must be a JSON object.'),
    ):
        command = f"echo '{arguments}' | inoue echo 2>&1 >/dev/null"
        assert await output(tool, command) == f'{error}\n\n[exit status 1]'
    assert await output(tool, 'inoue shell 2>&1') == "Tool 'shell' not found\n\n[exit status 1]"
    assert calls[:2] == [
        '[inoue echo {"text": "bad"} failed: "The text is bad."]',
        '''[inoue echo {"text": 1} failed: "Input validation error: 1 is not of type 'string'"]''',
    ]


async def test_a_call_saves_each_image_of_its_result_as_a_file(stopped: list[str]):
    @tool('draw', 'Draw.', {})
    async def draw(_args: dict[str, Any]) -> dict[str, Any]:
        return image(b'pixels', 'image/png')

    calls: list[str] = []
    path, status = (await output(calling(draw, calls=calls), 'inoue draw')).split('\n\n')
    assert calls == ['[inoue draw {}: "image"]']
    try:
        assert path.endswith('.png')
        assert Path(path).read_bytes() == b'pixels'
        assert status == '[exit status 0]'
    finally:
        Path(path).unlink()


async def test_a_call_ends_with_the_command_that_made_it(stopped: list[str]):
    ended = asyncio.Event()

    @tool('wait', 'Wait.', {})
    async def wait(_args: dict[str, Any]) -> dict[str, Any]:
        try:
            await asyncio.sleep(30)
        finally:
            ended.set()
        return {'content': []}

    calls: list[str] = []
    shown = await output(calling(wait, calls=calls), 'timeout 0.5 inoue wait')
    assert shown == '\n[exit status 124]'
    assert calls == ['[inoue wait {} cancelled]']
    assert ended.is_set()


async def test_the_command_that_calls_tools_lasts_only_as_long_as_its_shell_command(
    stopped: list[str],
):
    tool = calling(echo)
    directory = Path((await output(tool, 'dirname "$(command -v inoue)"')).split('\n')[0])
    assert directory.is_absolute()
    assert not directory.exists()


@pytest.mark.parametrize('name', shell.FILE_TOOLS)
async def test_the_file_tools_write_only_in_a_turn_that_allows_the_shell_and_log_every_call(
    caplog: pytest.LogCaptureFixture, name: str
):
    allowed = False
    matcher = shell.file_hook('/m', 42, lambda: allowed)
    assert matcher.matcher is not None
    assert re.fullmatch(matcher.matcher, name)
    [gate] = matcher.hooks
    call = cast(
        'HookInput',
        {
            'hook_event_name': 'PreToolUse',
            'tool_name': name,
            'tool_input': {'file_path': '/m/a.md'},
        },
    )

    def decision(out: HookJSONOutput) -> object:
        return cast('dict', out)['hookSpecificOutput']['permissionDecision']

    assert decision(await gate(call, None, MagicMock())) == 'deny'
    allowed = True
    assert decision(await gate(call, None, MagicMock())) == 'allow'
    refusal, write = [r for r in caplog.records if r.getMessage().startswith(f'{name}: 42:')]
    assert (refusal.levelname, write.levelname) == ('WARNING', 'INFO')
    assert write.getMessage() == f'{name}: 42: /m/a.md'


@pytest.mark.parametrize(
    ('path', 'inside'),
    [
        ('chat/a.md', True),
        ('chat/sub/../a.md', True),
        ('chat/../secret', False),
        ('chat/link/secret', False),
        ('secret', False),
        # This process, which the test runs in the working directory, would
        # resolve it inside.
        ('/proc/self/cwd/a.md', False),
    ],
)
async def test_read_reaches_outside_the_working_directory_only_in_a_turn_that_allows_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, inside: bool
):
    (tmp_path / 'chat' / 'sub').mkdir(parents=True)
    monkeypatch.chdir(tmp_path / 'chat')
    (tmp_path / 'chat' / 'link').symlink_to(tmp_path)
    allowed = False
    [gate] = shell.file_hook(str(tmp_path / 'chat'), 42, lambda: allowed).hooks
    call = cast(
        'HookInput',
        {
            'hook_event_name': 'PreToolUse',
            'tool_name': 'Read',
            'tool_input': {'file_path': str(tmp_path / path)},
        },
    )

    async def decision() -> object:
        return cast('dict', await gate(call, None, MagicMock()))['hookSpecificOutput'][
            'permissionDecision'
        ]

    assert await decision() == ('allow' if inside else 'deny')
    allowed = True
    assert await decision() == 'allow'


async def test_read_takes_only_an_absolute_path_in_a_turn_that_does_not_allow_the_shell():
    [gate] = shell.file_hook('/m', 42, lambda: False).hooks
    call = cast(
        'HookInput',
        {'hook_event_name': 'PreToolUse', 'tool_name': 'Read', 'tool_input': {'file_path': 'a'}},
    )
    out = cast('dict', await gate(call, None, MagicMock()))['hookSpecificOutput']
    assert out['permissionDecision'] == 'deny'


async def fetched(url: str, *, allowed: bool) -> dict[str, Any]:
    '''What the web fetch hook decides about `url` in a turn that `allowed`
    the shell or not.'''
    matcher = shell.fetch_hook(42, lambda: allowed)
    assert matcher.matcher is not None
    assert re.fullmatch(matcher.matcher, 'WebFetch')
    [gate] = matcher.hooks
    call = cast(
        'HookInput',
        {
            'hook_event_name': 'PreToolUse',
            'tool_name': 'WebFetch',
            'tool_input': {'url': url, 'prompt': 'what'},
        },
    )
    return cast('dict[str, Any]', await gate(call, None, MagicMock()))


@pytest.mark.parametrize(
    'url',
    [
        'http://localhost:8080/a',
        'https://127.0.0.1/',
        # Forms of an IPv4 address that the URL parser of the CLI also reads.
        'http://2130706433/',
        'http://0x7f.1/',
        # The parser of the CLI ends the host at `\`, where 1.1.1.1 is a path.
        'https://127.0.0.1\\@1.1.1.1/',
        'https://[::1]/',
        'https://[::ffff:127.0.0.1]/',
        'https://10.0.0.5/logs',
        'https://192.168.1.1/',
        'http://169.254.169.254/latest/meta-data/',
        'https://[fe80::1%25eth0]/',
        'file:///etc/passwd',
    ],
)
async def test_a_fetch_reaches_only_public_addresses_in_a_turn_without_the_shell(
    caplog: pytest.LogCaptureFixture, url: str
):
    out = (await fetched(url, allowed=False))['hookSpecificOutput']
    assert out['permissionDecision'] == 'deny'
    assert [r.levelname for r in caplog.records] == ['WARNING']
    assert await fetched(url, allowed=True) == {}


async def test_a_fetch_of_a_public_address_passes():
    assert await fetched('https://1.1.1.1/a', allowed=False) == {}
    assert await fetched('https://[2606:4700:4700::1111]/', allowed=False) == {}


async def test_a_fetch_is_refused_when_one_address_of_its_host_is_not_public(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    async def resolve(host: str, port: None) -> list[tuple[object, ...]]:
        assert (host, port) == ('mixed.example', None)
        return [(0, 0, 0, '', ('8.8.8.8', 0)), (0, 0, 0, '', ('10.1.2.3', 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), 'getaddrinfo', resolve)
    out = (await fetched('https://mixed.example/', allowed=False))['hookSpecificOutput']
    assert out['permissionDecisionReason'] == (
        'Fetching https://mixed.example/ is not allowed in this turn.'
    )
    assert caplog.records[-1].getMessage().endswith(': 10.1.2.3')


async def test_a_fetch_of_a_host_without_an_address_is_refused(monkeypatch: pytest.MonkeyPatch):
    async def resolve(_host: str, _port: None) -> list[tuple[object, ...]]:
        raise OSError(-2, 'Name or service not known')

    monkeypatch.setattr(asyncio.get_running_loop(), 'getaddrinfo', resolve)
    out = (await fetched('https://nowhere.example/', allowed=False))['hookSpecificOutput']
    assert out['permissionDecision'] == 'deny'
    assert out['permissionDecisionReason'] == (
        'Fetching https://nowhere.example/ is not allowed in this turn.'
    )
