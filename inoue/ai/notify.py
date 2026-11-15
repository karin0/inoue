'''The `notify` of the `on_request` of a widget or a page, which starts turns
of agents, and the requests that agents send to the `on_request`.'''

from .agents import agent_id, thread_of

# The turns of other agents that the requests of agents to one widget or page
# may start after a request of `USER_ID`, so that agents that keep starting
# the turns of each other stop.
WAKES = 25

# The turns that are left for the widget of a message or the page of an id.
_left: dict[int | str, int] = {}


def texts(notify: object, owner: int) -> dict[int, str]:
    '''The texts of the `notify` of an `on_request` by the topics of the agents
    whose turns they start, where a string is for the agent of the topic
    `owner`.'''
    match notify:
        case None:
            return {}
        case str():
            return {owner: notify}
        case dict():
            woken: dict[int, str] = {}
            for agent, text in notify.items():
                if not isinstance(text, str) or (thread_id := thread_of(agent)) is None:
                    break
                woken[thread_id] = text
            else:
                return woken
    raise ValueError(f'Invalid notify: {notify}')


def requester(by: int | None) -> dict[str, str]:
    '''The fields that the stdin of an `on_request` has for a request of the
    agent of the topic `by`, or of `USER_ID` for None.'''
    return {} if by is None else {'agent': agent_id(by)}


def admit(target: int | str, by: int | None):
    '''Takes a request to `target` like `requester`, which `USER_ID` sends at
    any time and an agent only while turns are left.'''
    if by is None:
        _left.pop(target, None)
    elif not _left.get(target, WAKES):
        raise ValueError(
            f'The requests of agents to this widget or page have started the {WAKES} turns of '
            'other agents that they may start until the owner sends it a request.'
        )


def started(target: int | str, woken: dict[int, str], by: int) -> dict[int, str]:
    '''The turns of `woken` that the request of the agent of the topic `by` to
    `target` starts, which are those of the other agents.'''
    others = {thread_id: text for thread_id, text in woken.items() if thread_id != by}
    _left[target] = max(0, _left.get(target, WAKES) - len(others))
    return others
