'''The `notify` of the `on_request` of a widget or a page, which starts turns
of agents, and the requests that agents send to the `on_request`.'''

from typing import TYPE_CHECKING

from .agents import agent_id, thread_of
from .remote import Remote, remote_of

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractAsyncContextManager

# The topic of an agent of this bot, or an agent of another bot.
type Agent = int | Remote
# Serves the tools of the agent of a topic to the `on_request` of its widgets
# and pages while one of them runs, and yields the directory that
# `shell.ask` takes.
type Tools = Callable[[int], AbstractAsyncContextManager[str]]

# The turns of other agents that the requests of agents to one widget or page
# may start after a request of `USER_ID`, so that agents that keep starting
# the turns of each other stop.
WAKES = 25

# The turns that are left for the widget of a message or the page of an id.
_left: dict[int | str, int] = {}


def texts(notify: object, owner: int) -> dict[Agent, str]:
    '''The texts of the `notify` of an `on_request` by the agents whose turns
    they start, where a string is for the agent of the topic `owner`.'''
    match notify:
        case None:
            return {}
        case str():
            return {owner: notify}
        case dict():
            woken: dict[Agent, str] = {}
            for id, text in notify.items():
                agent = remote_of(id) if '@' in id else thread_of(id)
                if not isinstance(text, str) or agent is None:
                    break
                woken[agent] = text
            else:
                return woken
    raise ValueError(f'Invalid notify: {notify}')


def requester(by: Agent | None) -> dict[str, str]:
    '''The fields that the stdin of an `on_request` has for a request of the
    agent `by`, or of `USER_ID` for None.'''
    match by:
        case None:
            return {}
        case int():
            return {'agent': agent_id(by)}
        case Remote():
            return {'agent': by.id}


def admit(target: int | str, by: Agent | None):
    '''Takes a request to `target` like `requester`, which `USER_ID` sends at
    any time and an agent only while turns are left.'''
    if by is None:
        _left.pop(target, None)
    elif not _left.get(target, WAKES):
        raise ValueError(
            f'The requests of agents to this widget or page have started the {WAKES} turns of '
            'other agents that they may start until the owner sends it a request.'
        )


def started(target: int | str, woken: Mapping[Agent, str], by: Agent) -> dict[Agent, str]:
    '''The turns of `woken` that the request of the agent `by` to `target`
    starts, which are those of the other agents.'''
    others = {agent: text for agent, text in woken.items() if agent != by}
    _left[target] = max(0, _left.get(target, WAKES) - len(others))
    return others
