import asyncio

from typing import TYPE_CHECKING

import pytest

from inoue import shell

if TYPE_CHECKING:
    from pathlib import Path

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
    out = await shell.run('echo out; echo err >&2; exit 3', 5, '/')
    assert out == 'out\nerr\n\n[exit status 3]'
    assert len(stopped) == 1


async def test_a_long_output_keeps_its_head_and_tail(stopped: list[str]):
    n = shell.KEEP_BYTES
    out = await shell.run(f'printf a%.0s $(seq {n}); printf b%.0s $(seq {n + 7}); printf c', 5, '/')
    head, tail = out.split('\n[8 bytes omitted]\n')
    assert head == 'a' * n
    assert tail == 'b' * (n - 1) + 'c\n[exit status 0]'


async def test_a_hung_command_times_out_and_is_stopped(
    monkeypatch: pytest.MonkeyPatch, stopped: list[str]
):
    monkeypatch.setattr(shell, 'GRACE_SECS', 0.1)
    with pytest.raises(TimeoutError):
        await shell.run('exec sleep 30', 0, '/')
    assert len(stopped) == 1


async def test_a_cancelled_turn_stops_the_command(stopped: list[str]):
    task = asyncio.create_task(shell.run('exec sleep 30', 5, '/'))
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
    tool = shell.shell_tool(str(tmp_path), 42, lambda: allowed)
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


@pytest.mark.parametrize('secs', [0, shell.MAX_SECS + 1])
async def test_the_tool_rejects_a_timeout_out_of_range(stopped: list[str], secs: int):
    tool = shell.shell_tool('/', 42, lambda: True)
    assert (await tool.handler({'command': 'true', 'timeout': secs}))['is_error']
    assert stopped == []


async def test_send_reaches_outside_the_directory_only_in_a_turn_with_the_shell(tmp_path: Path):
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    (cwd / 'a.png').write_bytes(b'png')
    outside = tmp_path / 'b.png'
    outside.write_bytes(b'png')
    (cwd / 'link.png').symlink_to(outside)
    allowed = False
    attached: list[Path] = []

    def attach(file: Path) -> bool:
        attached.append(file)
        return True

    send = shell.send_tool(str(cwd), 42, lambda: allowed, attach)
    assert not (await send.handler({'path': 'a.png'}))['is_error']
    assert (await send.handler({'path': str(outside)}))['is_error']
    assert (await send.handler({'path': 'link.png'}))['is_error']
    assert (await send.handler({'path': '../b.png'}))['is_error']
    assert attached == [cwd / 'a.png']

    allowed = True
    assert not (await send.handler({'path': str(outside)}))['is_error']
    assert not (await send.handler({'path': 'link.png'}))['is_error']
    assert attached == [cwd / 'a.png', outside, cwd / 'link.png']


async def test_send_reads_and_writes_the_home_directory_as_a_tilde(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'a.png').write_bytes(b'png')
    send = shell.send_tool(str(tmp_path / 'cwd'), 42, lambda: True, lambda _: True)
    result = await send.handler({'path': '~/a.png'})
    assert result['content'][0]['text'] == '~/a.png will be sent with the answer.'


async def test_send_attaches_one_file_a_turn(tmp_path: Path):
    (tmp_path / 'a.png').write_bytes(b'png')
    attached: list[Path] = []

    def attach(file: Path) -> bool:
        attached.append(file)
        return len(attached) == 1

    send = shell.send_tool(str(tmp_path), 42, lambda: True, attach)
    assert (await send.handler({'path': 'b.png'}))['is_error']
    assert not (await send.handler({'path': 'a.png'}))['is_error']
    assert (await send.handler({'path': str(tmp_path / 'a.png')}))['is_error']
    assert attached == [tmp_path / 'a.png'] * 2


async def test_send_rejects_a_file_over_the_upload_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(shell, 'UPLOAD_LIMIT', 2)
    (tmp_path / 'a').write_bytes(b'abc')
    attached: list[Path] = []
    send = shell.send_tool(str(tmp_path), 42, lambda: True, lambda f: not attached.append(f))
    assert (await send.handler({'path': 'a'}))['is_error']
    assert attached == []
