'''The tasks that the session of the private chat of `USER_ID` with the bot sets
for turns of their own, and the quota that holds back the turns without a
message of `USER_ID`.'''

import json
import math
import time

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

from claude_agent_sdk import tool

from inoue.log import log

from .chat_tools import Fields, ToolResult, error, stamp

if TYPE_CHECKING:
    from claude_agent_sdk import RateLimitInfo, SdkMcpTool

# The share of a quota window from which no turn without a message of
# `USER_ID` starts until the window resets.
QUOTA_LIMIT = 0.8


@dataclass(frozen=True, slots=True)
class Task:
    id: int
    thread_id: int
    # Unix seconds.
    at: int
    note: str
    # Whether a turn without a message of `USER_ID` set the task.
    unattended: bool

    def fields(self) -> Fields:
        return {
            'id': self.id,
            'at': stamp(datetime.fromtimestamp(self.at)),
            'note': self.note,
            'by': 'bot' if self.unattended else 'owner',
        }


class Planner(Protocol):
    def add_task(self, at: int, note: str) -> int:
        '''Sets a task and returns its id.'''
        ...

    def tasks(self) -> list[Task]: ...

    def cancel_task(self, id: int) -> bool: ...


class ScheduleArgs(TypedDict):
    at: NotRequired[str]
    note: NotRequired[str]
    cancel: NotRequired[int]


def _text(text: str) -> ToolResult:
    return {'content': [{'type': 'text', 'text': text}]}


def schedule_tool(planner: Planner) -> SdkMcpTool[ScheduleArgs]:
    @tool(
        'schedule',
        'Set, list or cancel the tasks of this chat, each of which starts a turn of its own '
        "at its time. With `at`, a time in the form of a message's `date`, and `note`, set a "
        'task with that note, which takes one of `turns_left` in a turn without a '
        'message. Without arguments, list the tasks, where `by` is `owner` for a task set in '
        'a turn about a message of your owner. With `cancel`, cancel the task with that id.',
        ScheduleArgs,
    )
    async def schedule(args: ScheduleArgs) -> ToolResult:
        match args:
            case {'at': str(at), 'note': str(note)} if len(args) == 2 and note.strip():
                try:
                    t = int(datetime.strptime(at, '%Y-%m-%d %H:%M %z').timestamp())
                except ValueError:
                    return error(f'`at` takes a time like {stamp(datetime.now())}.')
                if t <= time.time():
                    return error(f'{at} has passed.')
                return _text(f'Set task {planner.add_task(t, note)}.')
            case {'cancel': int(id)} if len(args) == 1:
                if not planner.cancel_task(id):
                    return error(f'No task {id}.')
                return _text(f'Cancelled task {id}.')
            case _ if not args:
                return _text(json.dumps([t.fields() for t in planner.tasks()], ensure_ascii=False))
            case _:
                return error('Give `at` and `note`, `cancel`, or nothing.')

    return schedule


class Quota:
    '''The latest quota that the CLI reported, as the time until which no turn
    without a message of `USER_ID` starts.'''

    __slots__ = ('until',)

    def __init__(self):
        self.until: float = 0

    def see(self, info: RateLimitInfo):
        # `unifiedWindows` is an internal field of the CLI, which gives the
        # used share of every window, while the share at the top appears only
        # when the status is no longer `allowed`.
        windows = info.raw.get('unifiedWindows') or {}
        resets = [
            w.get('resetsAt', math.inf)
            for w in windows.values()
            if w.get('utilization', 0) >= QUOTA_LIMIT
        ]
        if info.status != 'allowed':
            resets.append(info.resets_at or math.inf)
        was = self.blocked()
        self.until = max(resets, default=0)
        if self.blocked() and not was:
            log.info('ai: quota: no unattended turn until %s', self.until)

    def blocked(self) -> bool:
        return time.time() < self.until


quota = Quota()
