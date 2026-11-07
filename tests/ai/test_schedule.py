import json
import time

from datetime import UTC, datetime, timedelta
from typing import cast

import pytest

from claude_agent_sdk import RateLimitInfo, RateLimitStatus

from inoue.ai.chat_tools import stamp
from inoue.ai.schedule import Quota, ScheduleArgs, Task, schedule_tool


class FakePlanner:
    def __init__(self):
        self.added: list[tuple[int, str]] = []

    def add_task(self, at: int, note: str) -> int:
        self.added.append((at, note))
        return len(self.added)

    def tasks(self) -> list[Task]:
        return [
            Task(id, 0, at, note, unattended=False) for id, (at, note) in enumerate(self.added, 1)
        ]

    def cancel_task(self, id: int) -> bool:
        return id <= len(self.added)


async def call(planner: FakePlanner, args: dict) -> tuple[bool, str]:
    r = await schedule_tool(planner).handler(cast('ScheduleArgs', args))
    return r.get('is_error', False), r['content'][0]['text']


async def test_a_task_falls_due_at_the_instant_that_at_gives_in_any_zone():
    planner = FakePlanner()
    t = datetime(2099, 1, 2, 3, 4, tzinfo=UTC)
    assert await call(planner, {'at': '2099-01-02 12:04 +0900', 'note': 'x'}) == (
        False,
        'Set task 1.',
    )
    assert planner.added == [(int(t.timestamp()), 'x')]
    [listed] = json.loads((await call(planner, {}))[1])
    assert listed == {'id': 1, 'at': stamp(t), 'note': 'x', 'by': 'owner'}


@pytest.mark.parametrize(
    'args',
    [
        {'at': '2099-01-02 12:04', 'note': 'x'},
        {'at': 'tomorrow', 'note': 'x'},
        {'at': '2099-01-02 12:04 +0900', 'note': ' '},
        {'at': '2099-01-02 12:04 +0900'},
        {'at': '2099-01-02 12:04 +0900', 'note': 'x', 'cancel': 1},
        {'note': 'x'},
    ],
)
async def test_a_task_needs_a_time_with_its_offset_and_a_note(args: dict):
    planner = FakePlanner()
    is_error, _ = await call(planner, args)
    assert is_error
    assert planner.added == []


async def test_a_time_that_has_passed_sets_no_task():
    planner = FakePlanner()
    past = stamp(datetime.now(UTC) - timedelta(minutes=1))
    assert await call(planner, {'at': past, 'note': 'x'}) == (True, f'{past} has passed.')
    assert planner.added == []


async def test_cancel_reports_a_missing_task():
    planner = FakePlanner()
    assert await call(planner, {'cancel': 1}) == (True, 'No task 1.')


def info(status: str, **windows: float) -> RateLimitInfo:
    return RateLimitInfo(
        cast('RateLimitStatus', status),
        resets_at=int(time.time()) + 50,
        raw={
            'unifiedWindows': {
                name: {'utilization': u, 'resetsAt': time.time() + i * 100}
                for i, (name, u) in enumerate(windows.items(), 1)
            }
        },
    )


def test_the_quota_holds_back_until_the_latest_window_near_its_limit_resets():
    quota = Quota()
    quota.see(info('allowed', five_hour=0.79, seven_day=0.2))
    assert not quota.blocked()
    quota.see(info('allowed', five_hour=0.8, seven_day=0.9))
    assert quota.blocked()
    assert 199 < quota.until - time.time() <= 200
    quota.see(info('allowed', five_hour=0.1, seven_day=0.1))
    assert not quota.blocked()


def test_a_status_other_than_allowed_holds_back_until_its_reset():
    quota = Quota()
    quota.see(info('allowed_warning', five_hour=0.5))
    assert 49 < quota.until - time.time() <= 50


def test_the_quota_falls_back_to_the_status_without_windows():
    quota = Quota()
    quota.see(RateLimitInfo('allowed', raw={}))
    assert not quota.blocked()
    quota.see(RateLimitInfo('rejected', raw={}))
    assert quota.blocked()
