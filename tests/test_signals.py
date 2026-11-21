import asyncio
import os
import signal

from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from bot import env
from bot.signals import _Stopper, on_signals

if TYPE_CHECKING:
    from collections.abc import Generator


class Driver:
    def __init__(self) -> None:
        self.events: list[object] = []
        self.drained = asyncio.Event()
        self.fails = False

    def on_error(self, e: Exception | None) -> None:
        self.events.append(e)

    async def drain(self) -> None:
        self.events.append('drain')
        await self.drained.wait()
        if self.fails:
            raise ValueError('boom')
        self.events.append('drained')


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Driver:
    monkeypatch.setattr(env, 'driver', d := Driver(), raising=False)
    return d


@contextmanager
def signals(driver: Driver) -> Generator[asyncio.Event]:
    '''Handles the signals as the bot does, and gives the event that its stop
    sets.'''
    stopped = asyncio.Event()

    def stop():
        driver.events.append('stop')
        stopped.set()

    on_signals(stop, lambda: True)
    try:
        yield stopped
    finally:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


async def test_a_signal_stops_the_bot_once_the_driver_drained(driver: Driver):
    with signals(driver) as stopped:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.01)
        # A later signal waits for the same drain.
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(0.01)
        assert driver.events == ['drain']
        driver.drained.set()
        async with asyncio.timeout(1):
            await stopped.wait()
    assert driver.events == ['drain', 'drained', 'stop']


async def test_a_drain_that_fails_still_stops_the_bot_and_reaches_the_driver(driver: Driver):
    driver.fails = True
    driver.drained.set()
    with signals(driver) as stopped:
        os.kill(os.getpid(), signal.SIGINT)
        async with asyncio.timeout(1):
            await stopped.wait()
        await asyncio.sleep(0)
    [drain, stop_event, error] = driver.events
    assert (drain, stop_event) == ('drain', 'stop')
    assert isinstance(error, ValueError)


def test_a_signal_before_the_bot_runs_stops_its_start_at_once(driver: Driver):
    stopper = _Stopper(lambda: driver.events.append('stop'), lambda: False)
    with pytest.raises(SystemExit):
        stopper.signaled(signal.SIGTERM)
    assert driver.events == []
