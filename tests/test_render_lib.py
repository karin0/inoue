import asyncio
import time

from unittest.mock import MagicMock

import pytest

from inoue import render_lib
from inoue.render_ctx import RenderContext
from inoue.render_lib import Promise, Tasks, communicate

from .fakes import settle


def _ctx() -> MagicMock:
    return MagicMock(name='ctx', spec=RenderContext)


async def test_empty_group_counts_zero():
    tasks = Tasks()
    assert not tasks
    assert tasks.count('k') == 0


async def test_finished_task_leaves_the_group_and_reports_done():
    tasks = Tasks()
    ctx = _ctx()

    async def coro():
        return 'done'

    task = asyncio.create_task(coro())
    tasks.create(task, ctx)
    assert tasks.count('k') == 1
    assert tasks

    await settle()
    assert tasks.count('k') == 0
    ctx._task_done.assert_called_once()


async def test_running_task_counts_only_its_chained_callbacks():
    tasks = Tasks()
    ctx = _ctx()
    seen: list[int] = []

    async def coro():
        seen.append(tasks.count('k'))

    task = asyncio.create_task(coro())
    promise = tasks.create(task, ctx)
    assert tasks.create(task, ctx) is promise
    assert tasks.count('k') == 1

    promise.then(lambda: None)
    promise.then(lambda: None)
    await settle()
    assert seen == [2]
    ctx._task_done.assert_called_once()


async def test_cancel_cancels_every_task():
    tasks = Tasks()
    ctx = _ctx()
    pending = [asyncio.create_task(asyncio.sleep(10)) for _ in range(2)]
    for task in pending:
        tasks.create(task, ctx)
    assert tasks.count('k') == 2

    tasks.cancel()
    await settle()
    assert all(task.cancelled() for task in pending)
    assert ctx._task_done.call_count == 2


async def test_task_result_resolves_its_promise():
    seen: list[int] = []

    async def coro():
        return 42

    Tasks().create(asyncio.create_task(coro()), _ctx()).then(seen.append)
    await settle()
    assert seen == [42]


async def test_failed_task_resolves_its_promise_to_nothing():
    seen: list[tuple] = []

    async def boom():
        raise RuntimeError('boom')

    Tasks().create(asyncio.create_task(boom()), _ctx()).then(lambda *args: seen.append(args))
    await settle()
    assert seen == [()]


async def test_cancelled_task_skips_its_callbacks():
    seen: list[None] = []
    task = asyncio.create_task(asyncio.sleep(10))
    Tasks().create(task, _ctx()).then(seen.append)
    task.cancel()
    await settle()
    assert seen == []


def test_then_chains_in_order():
    seen: list[tuple[str, int]] = []
    p: Promise = Promise()

    def f(v):
        seen.append(('f', v))
        return v * 2

    def g(v):
        seen.append(('g', v))
        return v + 1

    p.then(f, g)
    p._resolve(3)
    assert seen == [('f', 3), ('g', 6)]


def test_then_on_a_resolved_promise_runs_immediately():
    seen: list[str] = []
    p: Promise = Promise()
    p._resolve('x')
    p.then(seen.append)
    assert seen == ['x']


def test_callback_returning_a_promise_waits_for_it():
    seen: list[str] = []
    inner: Promise = Promise()
    head: Promise = Promise(lambda _: inner)
    head.then(seen.append)
    head._resolve(1)
    assert seen == []

    inner._resolve('done')
    assert seen == ['done']


def test_promise_resolving_to_itself_is_a_loop():
    p: Promise = Promise(lambda _: p)
    with pytest.raises(ValueError, match='loop'):
        p._resolve(1)


def test_promises_resolving_to_each_other_are_circular():
    a: Promise = Promise(lambda _: b)
    b: Promise = Promise(lambda _: a)
    a._resolve(1)
    with pytest.raises(ValueError, match='circular'):
        b._resolve(1)


def test_cancel_propagates_to_chained_callbacks():
    seen: list[str] = []
    p: Promise = Promise()
    p.then(seen.append)
    p._cancel()
    assert seen == []


def test_then_rejects_non_callable():
    with pytest.raises(TypeError):
        Promise().then('x')  # pyright: ignore[reportArgumentType] -- the wrong type is the input


async def test_a_command_that_leaves_a_process_behind_ends_without_its_output(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(render_lib, 'COMMAND_SECS', 0.1)
    monkeypatch.setattr(render_lib, 'STOP_SECS', 0.1)
    start = time.monotonic()
    # The `sleep` keeps the pipes of the command open after its shell exits.
    result = await communicate('sleep 3 &', None)
    assert time.monotonic() - start < 2
    assert result['stdout'] == result['stderr'] == ''
    assert result['returncode'] == 137
