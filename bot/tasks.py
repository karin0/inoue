import asyncio

from typing import TYPE_CHECKING

from . import env

if TYPE_CHECKING:
    from collections.abc import Coroutine

# The loop keeps only weak references to its tasks.
_tasks: set[asyncio.Task] = set()


def create_task[T](coro: Coroutine[object, object, T]) -> asyncio.Task[T]:
    '''Runs `coro` in the background, passes its exception to the driver, and
    keeps the bot from exiting before it finishes.'''
    task = asyncio.create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_done)
    return task


def _done(task: asyncio.Task) -> None:
    _tasks.discard(task)
    if not task.cancelled() and isinstance(e := task.exception(), Exception):
        env.driver.on_error(e)


async def _drain() -> None:
    while _tasks:
        await asyncio.gather(*_tasks, return_exceptions=True)


async def stop() -> None:
    '''Stops the driver after every task of `create_task` has finished, and
    waits for the tasks that the driver starts while it stops.'''
    await _drain()
    await env.driver.post_stop()
    await _drain()
