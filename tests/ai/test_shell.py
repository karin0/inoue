import asyncio
import os
import re

from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock

import pytest

from inoue.ai import shell
from inoue.text import tilde

if TYPE_CHECKING:
    from pathlib import Path

    from claude_agent_sdk import HookInput, HookJSONOutput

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
    assert out == 'out\nerr\n\n[exit status 3]'
    assert len(stopped) == 1


async def test_a_long_output_keeps_its_head_and_tail(stopped: list[str]):
    n = shell.KEEP_BYTES
    out = await shell.run(
        f'printf a%.0s $(seq {n}); printf b%.0s $(seq {n + 7}); printf c', 5, '/', os.environ
    )
    head, tail = out.split('\n[8 bytes omitted]\n')
    assert head == 'a' * n
    assert tail == 'b' * (n - 1) + 'c\n[exit status 0]'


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
    tool = shell.shell_tool(str(tmp_path), 42, 'sid', None, lambda: allowed)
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
    assert run.getMessage().endswith('done\n\n[exit status 0]')


async def test_each_command_starts_in_the_directory_that_the_tool_names(tmp_path: Path):
    (tmp_path / 'a').mkdir()
    tool = shell.shell_tool(str(tmp_path), 42, 'sid', None, lambda: True)
    assert f'in a new shell in {tilde(str(tmp_path))},' in tool.description
    await tool.handler({'command': 'cd a'})
    result = await tool.handler({'command': 'pwd'})
    assert result['content'][0]['text'].startswith(f'{tmp_path}\n')


@pytest.mark.parametrize('secs', [0, shell.MAX_SECS + 1])
async def test_the_tool_rejects_a_timeout_out_of_range(stopped: list[str], secs: int):
    tool = shell.shell_tool('/', 42, 'sid', None, lambda: True)
    assert (await tool.handler({'command': 'true', 'timeout': secs}))['is_error']
    assert stopped == []


async def test_a_command_sees_the_ids_of_its_session_and_its_agent_at_its_start_and_the_ai_env(
    monkeypatch: pytest.MonkeyPatch, stopped: list[str]
):
    monkeypatch.setattr(shell, 'AI_ENV', {'GIT_CONFIG_GLOBAL': '/app/gitconfig'})
    ids = iter(('topic-7', 'claw'))
    tool = shell.shell_tool('/', 42, 'sid', lambda: next(ids), lambda: True)
    bare = shell.shell_tool('/', 42, 'sid', None, lambda: True)
    command = 'echo "$INOUE_SESSION_ID ${INOUE_AGENT_ID-unset} $GIT_CONFIG_GLOBAL"'
    for t, shown in ((tool, 'topic-7'), (tool, 'claw'), (bare, 'unset')):
        out = await t.handler({'command': command})
        assert out['content'][0]['text'] == f'sid {shown} /app/gitconfig\n\n[exit status 0]'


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
