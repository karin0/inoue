import asyncio

import pytest

from bot import create_task, env, tasks


class Driver:
    def __init__(self) -> None:
        self.events: list[object] = []

    def on_error(self, e: Exception | None) -> None:
        self.events.append(e)

    async def post_stop(self) -> None:
        self.events.append('post_stop')
        create_task(self.log('stopped'))

    async def log(self, event: str) -> None:
        await asyncio.sleep(0.01)
        self.events.append(event)

    async def notify(self) -> None:
        await asyncio.sleep(0.01)
        create_task(self.log('notified'))


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Driver:
    monkeypatch.setattr(env, 'driver', d := Driver(), raising=False)
    return d


async def test_the_driver_receives_the_exception_of_a_task_but_not_its_cancellation(
    driver: Driver,
):
    errors: list[dict[str, object]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: errors.append(context))

    async def fail() -> None:
        raise ValueError('boom')

    create_task(fail())
    create_task(asyncio.sleep(10)).cancel()
    await tasks.stop()
    [e, stopped] = driver.events[:2]
    assert isinstance(e, ValueError)
    assert stopped == 'post_stop'
    assert not errors


async def test_the_bot_stops_the_driver_after_its_tasks_and_waits_for_those_of_the_driver(
    driver: Driver,
):
    create_task(driver.notify())
    await tasks.stop()
    assert driver.events == ['notified', 'post_stop', 'stopped']
