import json
import time

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

import pytest

from claude_agent_sdk import RateLimitInfo, RateLimitStatus

from inoue.ai import schedule
from inoue.ai.chat_tools import stamp
from inoue.ai.schedule import Quota, ScheduleArgs, Task, TellArgs, report, schedule_tool, tell_tool

if TYPE_CHECKING:
    from pathlib import Path


class FakePlanner:
    def __init__(self):
        self.added: list[tuple[int, str]] = []
        self.ephemeral: list[bool] = []
        self.told: list[tuple[str, str]] = []

    def add_task(self, at: int, note: str, *, ephemeral: bool) -> int:
        self.added.append((at, note))
        self.ephemeral.append(ephemeral)
        return len(self.added)

    def tasks(self) -> list[Task]:
        return [
            Task(id, 0, at, note, unattended=False, source=0, message_id=None)
            for id, (at, note) in enumerate(self.added, 1)
        ]

    def cancel_task(self, id: int) -> bool:
        return id <= len(self.added)

    async def tell(self, agent: str, text: str):
        self.told.append((agent, text))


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
    assert listed == {'id': 1, 'at': stamp(t), 'note': 'x'}


@pytest.mark.parametrize(
    'args',
    [
        {'at': '2099-01-02 12:04', 'note': 'x'},
        {'at': 'tomorrow', 'note': 'x'},
        {'at': '2099-01-02 12:04 +0900', 'note': 'x', 'cancel': 1},
    ],
)
async def test_a_task_needs_a_time_with_its_offset_and_no_cancel(args: dict):
    planner = FakePlanner()
    is_error, _ = await call(planner, args)
    assert is_error
    assert planner.added == []


async def test_a_task_without_a_time_falls_due_now():
    planner = FakePlanner()
    before = int(time.time())
    assert await call(planner, {'note': 'x'}) == (False, 'Set task 1.')
    [(at, note)] = planner.added
    assert before <= at <= time.time()
    assert note == 'x'


@pytest.mark.parametrize('args', [{'at': '2099-01-02 12:04 +0900'}, {'note': ' '}])
async def test_a_task_may_have_no_note(args: dict):
    planner = FakePlanner()
    assert await call(planner, args) == (False, 'Set task 1.')
    [(_, note)] = planner.added
    assert note == ''


async def test_a_task_is_ephemeral_only_when_asked():
    planner = FakePlanner()
    await call(planner, {'note': 'x'})
    await call(planner, {'ephemeral': True})
    assert planner.ephemeral == [False, True]


async def tell(planner: FakePlanner, args: dict) -> tuple[bool, str]:
    r = await tell_tool(planner).handler(cast('TellArgs', args))
    return r.get('is_error', False), r['content'][0]['text']


async def test_tell_sends_a_stripped_text_and_refuses_an_empty_one():
    planner = FakePlanner()
    assert await tell(planner, {'agent': 'claw', 'text': ' hi\n'}) == (
        False,
        'Sent to agent claw.',
    )
    assert await tell(planner, {'agent': 'claw', 'text': ' '}) == (True, '`text` is empty.')
    assert planner.told == [('claw', 'hi')]


def test_only_a_task_set_in_a_turn_without_a_message_of_the_owner_is_unattended():
    assert (
        Task(1, 3, 0, 'x', unattended=True, source=3, message_id=None).fields()['unattended']
        is True
    )
    assert (
        'unattended' not in Task(1, 3, 0, 'x', unattended=False, source=3, message_id=None).fields()
    )


async def test_a_time_that_has_passed_sets_no_task():
    planner = FakePlanner()
    past = stamp(datetime.now(UTC) - timedelta(minutes=1))
    assert await call(planner, {'at': past, 'note': 'x'}) == (True, f'{past} has passed.')
    assert planner.added == []


async def test_cancel_reports_a_missing_task():
    planner = FakePlanner()
    assert await call(planner, {'cancel': 1}) == (True, 'No task 1.')


HOUR = 3600
DAY = 24 * HOUR


def info(status: str, **windows: tuple[float, float]) -> RateLimitInfo:
    '''A report whose `windows` give each window's used share and the seconds
    until it resets.'''
    now = time.time()
    return RateLimitInfo(
        cast('RateLimitStatus', status),
        resets_at=int(now) + 50,
        raw={
            'unifiedWindows': {
                name: {'utilization': used, 'resetsAt': now + left}
                for name, (used, left) in windows.items()
            }
        },
    )


def test_a_window_just_begun_is_low_past_80_percent():
    quota = Quota()
    quota.see(info('allowed', five_hour=(0.79, 5 * HOUR), seven_day=(0.2, 7 * DAY)))
    assert not quota.low()
    quota.see(info('allowed', five_hour=(0.81, 5 * HOUR), seven_day=(0.2, 7 * DAY)))
    assert quota.low()


def test_a_window_is_low_until_its_quota_left_covers_the_time_left():
    quota = Quota()
    # 15% left covers 0.15 / 0.2 of a week before the reset.
    quota.see(info('allowed', seven_day=(0.85, 6 * DAY)))
    assert 0.75 * DAY - 1 < quota.until - time.time() <= 0.75 * DAY
    quota.see(info('allowed', five_hour=(0.1, HOUR)))
    assert not quota.low()


def test_a_window_about_to_reset_can_be_used_up():
    quota = Quota()
    quota.see(info('allowed', seven_day=(0.95, DAY)))
    assert not quota.low()


def test_a_window_of_unknown_length_is_low_from_80_percent_until_it_resets():
    quota = Quota()
    quota.see(info('allowed', seven_day_opus=(0.79, HOUR)))
    assert not quota.low()
    quota.see(info('allowed', seven_day_opus=(0.8, HOUR)))
    assert HOUR - 1 < quota.until - time.time() <= HOUR


def test_a_warning_leaves_the_quota_to_the_windows_and_a_rejection_is_low_until_its_reset():
    quota = Quota()
    quota.see(info('allowed_warning', seven_day=(0.92, 1.5 * DAY)))
    assert not quota.low()
    quota.see(info('rejected', five_hour=(0.5, 5 * HOUR)))
    assert 49 < quota.until - time.time() <= 50


def test_the_quota_falls_back_to_the_status_without_windows():
    quota = Quota()
    quota.see(RateLimitInfo('allowed', raw={}))
    assert not quota.low()
    quota.see(RateLimitInfo('allowed_warning', raw={}))
    assert quota.low()


def test_the_log_shows_the_status_and_the_windows_when_the_quota_turns_low_or_enough(
    caplog: pytest.LogCaptureFixture,
):
    quota = Quota()
    quota.see(info('allowed', five_hour=(0.1, HOUR), seven_day=(0.5, DAY)))
    rejection = info('rejected', five_hour=(0.15, HOUR), seven_day=(0.92, DAY))
    quota.see(rejection)
    quota.see(info('rejected', five_hour=(0.16, HOUR), seven_day=(0.92, DAY)))
    quota.see(info('allowed', five_hour=(0.16, HOUR), seven_day=(0.92, DAY)))
    assert [r.getMessage() for r in caplog.records] == [
        (f'ai: quota: low until {rejection.resets_at}: rejected; five_hour 15%, seven_day 92%'),
        'ai: quota: enough: allowed; five_hour 16%, seven_day 92%',
    ]


async def test_the_status_command_gets_the_quota_as_the_status_line_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    out = tmp_path / 'status.json'
    monkeypatch.setattr(schedule, 'STATUS_COMMAND', ('sh', '-c', f'cat > {out}'))
    windows = {
        'five_hour': {'utilization': 0.125, 'resetsAt': 1789071000},
        'seven_day': {'utilization': 0.5, 'resetsAt': 1789500000},
        'seven_day_overage_included': {'utilization': 0.1, 'resetsAt': 1789500000},
    }
    await report('sid', RateLimitInfo('allowed', raw={'unifiedWindows': windows}))
    assert json.loads(out.read_text()) == {
        'session_id': 'sid',
        'rate_limits': {
            'five_hour': {'used_percentage': 12.5, 'resets_at': 1789071000},
            'seven_day': {'used_percentage': 50, 'resets_at': 1789500000},
        },
    }


async def test_the_status_command_runs_only_with_the_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    out = tmp_path / 'status.json'
    monkeypatch.setattr(schedule, 'STATUS_COMMAND', ('sh', '-c', f'cat > {out}'))
    await report('sid', RateLimitInfo('rejected', raw={}))
    assert not out.exists()


@pytest.mark.parametrize(
    ('command', 'warning'),
    [('exit 3', 'ai: status: exit status 3'), ('exec sleep 30', 'ai: status: timed out')],
)
async def test_a_failed_status_command_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, command: str, warning: str
):
    monkeypatch.setattr(schedule, 'STATUS_COMMAND', ('sh', '-c', command))
    monkeypatch.setattr(schedule, 'STATUS_SECS', 0.2)
    windows = {'five_hour': {'utilization': 0.1, 'resetsAt': 1789071000}}
    await report('sid', RateLimitInfo('allowed', raw={'unifiedWindows': windows}))
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [('WARNING', warning)]


def test_only_a_low_quota_gives_its_status_and_windows_to_a_turn():
    quota = Quota()
    assert quota.fields() is None
    reset = time.time() + DAY
    windows = {
        'five_hour': {'utilization': 0.1, 'resetsAt': reset},
        'seven_day': {'utilization': 0.97, 'resetsAt': reset},
    }
    quota.see(RateLimitInfo('allowed_warning', raw={'unifiedWindows': windows}))
    at = stamp(datetime.fromtimestamp(reset))
    assert quota.fields() == {
        'status': 'allowed_warning',
        'five_hour': {'used': '10%', 'resets': at},
        'seven_day': {'used': '97%', 'resets': at},
    }
    quota.see(info('allowed', seven_day=(0.5, DAY)))
    assert quota.fields() is None


def test_a_low_quota_without_windows_gives_the_reset_of_its_status():
    quota = Quota()
    reset = int(time.time()) + DAY
    quota.see(RateLimitInfo('rejected', resets_at=reset, raw={}))
    assert quota.fields() == {'status': 'rejected', 'resets': stamp(datetime.fromtimestamp(reset))}


def test_usage_shows_the_latest_quota_with_its_time(monkeypatch: pytest.MonkeyPatch):
    quota = Quota()
    assert quota.text() == 'Quota: unknown until the next turn.'
    now = time.time()
    monkeypatch.setattr(time, 'time', lambda: now)
    seen = stamp(datetime.fromtimestamp(now))
    reset = stamp(datetime.fromtimestamp(now + DAY))
    quota.see(info('allowed', five_hour=(0.02, DAY), seven_day=(0.44, DAY)))
    assert quota.text() == (
        f'Quota at {seen}: allowed\n'
        f'five_hour: 2% used, resets {reset}\n'
        f'seven_day: 44% used, resets {reset}'
    )
    quota.see(RateLimitInfo('rejected', resets_at=int(now) + DAY, raw={}))
    assert quota.text() == f'Quota at {seen}: rejected\nResets {reset}'


def test_the_quota_gives_a_widget_its_times_and_the_length_of_each_window(
    monkeypatch: pytest.MonkeyPatch,
):
    quota = Quota()
    assert quota.data() is None
    now = time.time()
    monkeypatch.setattr(time, 'time', lambda: now)
    quota.see(info('allowed', five_hour=(0.02, HOUR), other=(0.5, DAY)))
    assert quota.data() == {
        'at': now,
        'status': 'allowed',
        'windows': {'five_hour': [0.02, now + HOUR, 5 * 3600], 'other': [0.5, now + DAY, None]},
    }
    quota.see(RateLimitInfo('rejected', resets_at=int(now) + DAY, raw={}))
    assert quota.data() == {'at': now, 'status': 'rejected', 'resets': int(now) + DAY}
