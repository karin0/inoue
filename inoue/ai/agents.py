'''The ids of the agents of the private chat of `USER_ID`, each of which runs the
session of one topic. `/name` gives an agent its id, and an agent without one has
the id `topic-<topic>`.'''

import re

from inoue.db import db
from inoue.env import USER_ID

_ID = re.compile(r'[a-z][a-z0-9-]{0,31}')
_TOPIC = re.compile(r'topic-(\d+)')


def agent_id(thread_id: int) -> str:
    return db.get_ai_agent_id(USER_ID, thread_id) or f'topic-{thread_id}'


def thread_of(agent: str) -> int | None:
    '''The topic of the agent `agent`, among the topics with a session.'''
    if (m := _TOPIC.fullmatch(agent)) is None:
        return db.ai_agent_thread(USER_ID, agent)
    t = int(m[1])
    row = db.get_ai_session(USER_ID, t)
    return t if row is not None and db.get_ai_agent_id(USER_ID, t) is None else None


def valid(agent: str) -> bool:
    '''Whether `/name` may give `agent`, which leaves `topic-<topic>` to the
    agents without an id.'''
    return _ID.fullmatch(agent) is not None and _TOPIC.fullmatch(agent) is None
