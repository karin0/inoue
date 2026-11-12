'''The tasks that the sessions of the private chat of `USER_ID` with the bot
set for turns of their own, the texts that they send each other, the reactions that
wait for the turns of the agents that wrote their messages, and the quota that the CLI
reports.'''

import asyncio
import json
import math
import os
import shlex
import time

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

from claude_agent_sdk import tool

from inoue.log import log

from .chat_tools import Fields, ToolResult, error, stamp

if TYPE_CHECKING:
    from claude_agent_sdk import RateLimitInfo, SdkMcpTool

    from .remote import Peer

# A command that takes the quota on its stdin in the form of the status line
# input of Claude Code, whose sessions here draw no status line.
STATUS_COMMAND = tuple(shlex.split(os.environ.get('AI_STATUS_COMMAND', '')))
STATUS_SECS = 5
# The windows that the status line input of Claude Code holds.
STATUS_WINDOWS = ('five_hour', 'seven_day')

# The share of a quota window that the turns about messages of `USER_ID` are
# taken to use over a whole window. A turn without such a message starts only
# while the window has more left than this share of the time until it resets,
# which leaves 20% of a window that has just begun and lets one about to reset
# be used up.
QUOTA_RESERVE = 0.2
# The length of each window of `unifiedWindows`.
WINDOW_SECS = {
    'five_hour': 5 * 3600,
    'seven_day': 7 * 24 * 3600,
    'seven_day_overage_included': 7 * 24 * 3600,
}


@dataclass(frozen=True, slots=True)
class Task:
    id: int
    thread_id: int
    # Unix seconds.
    at: int
    note: str
    # Whether a turn without a message of `USER_ID` set the task.
    unattended: bool
    # The topic whose session set the task. A task for another topic is a text
    # that the tell tool sent, which waits in the task table until its turn runs.
    # A task of an agent of another bot has that bot here.
    source: int
    # The message that a reaction of the task is to, whose emoji the note holds.
    # A reaction of `USER_ID` has its own topic as `source`, and that of another
    # agent the topic of that agent. A reaction of an agent of another bot is to
    # a message of the chat with that bot.
    message_id: int | None
    peer: Peer | None = None
    # Whether the turn of the task runs in a copy of the session.
    ephemeral: bool = False

    def fields(self) -> Fields:
        fields: Fields = {
            'id': self.id,
            'at': stamp(datetime.fromtimestamp(self.at)),
            'note': self.note,
        }
        if self.unattended:
            fields['unattended'] = True
        if self.ephemeral:
            fields['ephemeral'] = True
        return fields


class Planner(Protocol):
    def add_task(self, at: int, note: str, *, ephemeral: bool) -> int:
        '''Sets a task for this session and returns its id.'''
        ...

    def tasks(self) -> list[Task]: ...

    def cancel_task(self, id: int) -> bool: ...

    async def tell(self, agent: str, text: str):
        '''Sends `text` to the agent with the id `agent`.'''
        ...


class ScheduleArgs(TypedDict):
    at: NotRequired[str]
    note: NotRequired[str]
    ephemeral: NotRequired[bool]
    cancel: NotRequired[int]


class TellArgs(TypedDict):
    agent: str
    text: str


def _text(text: str) -> ToolResult:
    return {'content': [{'type': 'text', 'text': text}]}


def schedule_tool(planner: Planner) -> SdkMcpTool[ScheduleArgs]:
    @tool(
        'schedule',
        'Set, list or cancel your tasks, each of which starts a turn of its own with the '
        'event `task` at its time. With `at`, `note` or `ephemeral`, set a task at `at`, '
        "a time in the form of a message's `date`, or now without it, with the `note` if "
        'given, whose turn is ephemeral when `ephemeral` is true. In a turn without a '
        'message, each task you set takes one of `turns_left`. Without arguments, list '
        'your tasks, where `unattended` marks a task set in a turn without a message of '
        'the owner. With `cancel`, cancel your task with that id.',
        ScheduleArgs,
    )
    async def schedule(args: ScheduleArgs) -> ToolResult:
        match args:
            case {'cancel': int(id)} if len(args) == 1:
                if not planner.cancel_task(id):
                    return error(f'No task {id}.')
                return _text(f'Cancelled task {id}.')
            case _ if not args:
                return _text(json.dumps([t.fields() for t in planner.tasks()], ensure_ascii=False))
            case _ if 'cancel' not in args:
                if (at := args.get('at')) is None:
                    t = int(time.time())
                else:
                    try:
                        t = int(datetime.strptime(at, '%Y-%m-%d %H:%M %z').timestamp())
                    except ValueError:
                        return error(f'`at` takes a time like {stamp(datetime.now())}.')
                    if t <= time.time():
                        return error(f'{at} has passed.')
                note = args.get('note', '').strip()
                ephemeral = args.get('ephemeral', False)
                return _text(f'Set task {planner.add_task(t, note, ephemeral=ephemeral)}.')
            case _:
                return error('Give `cancel` alone.')

    return schedule


def tell_tool(planner: Planner) -> SdkMcpTool[TellArgs]:
    @tool(
        'tell',
        'Send `text` to the agent with the id `agent`, which gets it as a message in a turn '
        'of its own. What an agent writes reaches only its own chat, so a reply is also sent '
        'through this tool and arrives in a later turn. In a turn without a message of the '
        'owner, each call takes one of `turns_left`.',
        TellArgs,
    )
    async def tell(args: TellArgs) -> ToolResult:
        if not (text := args['text'].strip()):
            return error('`text` is empty.')
        await planner.tell(args['agent'], text)
        return _text(f'Sent to agent {args["agent"]}.')

    return tell


class Quota:
    '''The latest quota that the CLI reported, and the time until which it is
    low for the turns without a message of `USER_ID`.'''

    __slots__ = ('until', '_seen')

    def __init__(self):
        self.until: float = 0
        # The time of the latest report, and the report.
        self._seen: tuple[float, RateLimitInfo] | None = None

    def see(self, info: RateLimitInfo):
        windows = _windows(info)
        holds = [_held(name, w['utilization'], w['resetsAt']) for name, w in windows.items()]
        if info.status == 'rejected' or not windows and info.status != 'allowed':
            holds.append(info.resets_at or math.inf)
        was = self.low()
        self.until = max(holds, default=0)
        self._seen = time.time(), info
        if self.low() != was:
            used = ', '.join(f'{name} {w["utilization"]:.0%}' for name, w in windows.items())
            state = f'low until {self.until:.0f}' if self.low() else 'enough'
            log.info('ai: quota: %s: %s; %s', state, info.status, used)

    def low(self) -> bool:
        return time.time() < self.until

    def fields(self) -> Fields | None:
        '''The `quota` of a turn without a message of `USER_ID`, which only a
        low quota gives.'''
        if self._seen is None or not self.low():
            return None
        info = self._seen[1]
        fields: Fields = {'status': info.status}
        for name, w in (windows := _windows(info)).items():
            fields[name] = {'used': f'{w["utilization"]:.0%}', 'resets': _stamp(w['resetsAt'])}
        if not windows and info.resets_at is not None:
            fields['resets'] = _stamp(info.resets_at)
        return fields

    def text(self) -> str:
        '''The latest quota with the time that the CLI reported it.'''
        if self._seen is None:
            return 'Quota: unknown until the next turn.'
        at, info = self._seen
        lines = [f'Quota at {_stamp(at)}: {info.status}']
        for name, w in (windows := _windows(info)).items():
            lines.append(f'{name}: {w["utilization"]:.0%} used, resets {_stamp(w["resetsAt"])}')
        if not windows and info.resets_at is not None:
            lines.append(f'Resets {_stamp(info.resets_at)}')
        return '\n'.join(lines)

    def data(self) -> Fields | None:
        '''The latest quota with its times in seconds since the epoch, where
        each window maps to its used share, its reset and its length.'''
        if self._seen is None:
            return None
        at, info = self._seen
        data: Fields = {'at': at, 'status': info.status}
        if windows := _windows(info):
            data['windows'] = {
                name: [w['utilization'], w['resetsAt'], WINDOW_SECS.get(name)]
                for name, w in windows.items()
            }
        elif info.resets_at is not None:
            data['resets'] = info.resets_at
        return data


def _windows(info: RateLimitInfo) -> dict[str, dict[str, float]]:
    # `unifiedWindows` is an internal field of the CLI, which gives the used
    # share of every window, while the share at the top appears only when the
    # status is no longer `allowed`. The status turns into `allowed_warning` at
    # an unpublished share, such as 92% of a week, so it counts only without the
    # windows.
    return info.raw.get('unifiedWindows') or {}


def _stamp(t: float) -> str:
    return stamp(datetime.fromtimestamp(t))


def _held(window: str, used: float, reset: float) -> float:
    '''The time until which the quota of `window` is low, when the time left
    shrinks to what its quota left can cover. A window of unknown length is
    taken to have just begun.'''
    if (secs := WINDOW_SECS.get(window)) is None:
        log.warning('ai: quota: unknown window %s', window)
        return reset if used >= 1 - QUOTA_RESERVE else 0
    return reset - (1 - used) / QUOTA_RESERVE * secs


quota = Quota()


async def report(session_id: str, info: RateLimitInfo):
    '''Passes the quota that `info` gives to `STATUS_COMMAND`.'''
    if not (STATUS_COMMAND and (windows := _windows(info))):
        return
    limits = {
        name: {'used_percentage': w['utilization'] * 100, 'resets_at': w['resetsAt']}
        for name in STATUS_WINDOWS
        if (w := windows.get(name)) is not None
    }
    data = json.dumps({'session_id': session_id, 'rate_limits': limits}).encode()
    proc = await asyncio.create_subprocess_exec(
        *STATUS_COMMAND, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL
    )
    try:
        async with asyncio.timeout(STATUS_SECS):
            await proc.communicate(data)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        log.warning('ai: status: timed out')
        return
    if proc.returncode:
        log.warning('ai: status: exit status %d', proc.returncode)
