'''The `notify` of the `on_request` of a page or a widget, which starts turns
of agents, and the requests that agents send to the `on_request`.'''

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .agents import agent_id, agent_with_id, reached
from .chat_tools import named
from .remote import Remote, remote_of

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractAsyncContextManager

    from .chat_tools import AgentKey, Fields

# An agent of this bot, or an agent of another bot.
type Agent = AgentKey | Remote


@dataclass(frozen=True, slots=True)
class Person:
    '''The Telegram account that sent a request from a page or a widget.'''

    id: int
    name: str | None
    username: str | None

    @classmethod
    def of(cls, user: Mapping[str, object]) -> Person:
        '''The person of `user`, a Telegram `User` as JSON.'''
        match user:
            case {'id': int(id)}:
                pass
            case _:
                raise TypeError(f'No user id: {user}')
        names = [n for k in ('first_name', 'last_name') if isinstance(n := user.get(k), str) and n]
        username = user.get('username')
        return cls(id, ' '.join(names) or None, username if isinstance(username, str) else None)


# Whoever sent a request to an `on_request`.
type Requester = Agent | Person

# Serves the tools of an agent to the `on_request` of its pages and widgets
# while one of them runs, and yields the directory that `shell.ask` takes.
type Tools = Callable[[AgentKey], AbstractAsyncContextManager[str]]

# The turns of other agents that the requests of agents to one page or widget
# may start after a request of `USER_ID`, so that agents that keep starting
# the turns of each other stop.
WAKES = 25

# The turns that are left for the page of an id or the widget of a message.
_left: dict[int | str, int] = {}


def texts(notify: object, owner: AgentKey) -> dict[Agent, str]:
    '''The texts of the `notify` of an `on_request` of the agent `owner` by
    the agents whose turns they start, where a string is for `owner`. An agent
    that no `notify` reaches sends none either, since the people of its chat
    would steer the turns of other agents through its pages.'''
    match notify:
        case None:
            return {}
        case _ if not reached(owner):
            raise ValueError(f'Notify of an agent of guest messages: {notify}')
        case str():
            return {owner: notify}
        case dict():
            woken: dict[Agent, str] = {}
            for id, text in notify.items():
                agent = remote_of(id) if '@' in id else agent_with_id(id)
                if not isinstance(text, str) or agent is None:
                    break
                woken[agent] = text
            else:
                return woken
    raise ValueError(f'Invalid notify: {notify}')


def requester(by: Requester) -> Fields:
    '''The field that the stdin of an `on_request` has for a request of `by`:
    the id of an agent as `agent`, or a person as `from`, whom Telegram gives
    with the request.'''
    match by:
        case Person(id=id, name=name, username=username):
            return {'from': {'id': id, **named(name, username, id)}}
        case int():
            return {'agent': agent_id(by)}
        case Remote():
            return {'agent': by.id}


def admit(target: int | str, by: Requester):
    '''Takes a request of `by` to `target`, which a person sends at any time
    and an agent only while turns are left.'''
    if isinstance(by, Person):
        _left.pop(target, None)
    elif not _left.get(target, WAKES):
        raise ValueError(
            f'The requests of agents to this page or widget have started the {WAKES} turns of '
            'other agents that they may start until the owner sends it a request.'
        )


def started(target: int | str, woken: Mapping[Agent, str], by: Agent) -> dict[Agent, str]:
    '''The turns of `woken` that the request of the agent `by` to `target`
    starts, which are those of the other agents.'''
    others = {agent: text for agent, text in woken.items() if agent != by}
    _left[target] = max(0, _left.get(target, WAKES) - len(others))
    return others
