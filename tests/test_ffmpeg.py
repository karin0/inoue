import asyncio

import pytest

from inoue import ffmpeg
from inoue.ffmpeg import communicate


async def test_a_process_is_killed_once_its_caller_times_out():
    proc = await asyncio.create_subprocess_exec('sleep', '10', stdout=asyncio.subprocess.PIPE)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await communicate(proc)
    assert proc.returncode is not None


async def test_a_process_is_killed_once_it_runs_too_long(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ffmpeg, 'PROCESS_SECS', 0.05)
    proc = await asyncio.create_subprocess_exec('sleep', '10', stdout=asyncio.subprocess.PIPE)
    with pytest.raises(TimeoutError):
        await communicate(proc)
    assert proc.returncode is not None
