import contextlib

from typing import TYPE_CHECKING

import pytest

from inoue.ai import session
from inoue.ai.chat_tools import AgentKey
from inoue.db import db
from inoue.env import USER_ID

if TYPE_CHECKING:
    from collections.abc import Generator

EAST = 31
SOUTH = 32


def agent_at(thread_id: int) -> AgentKey:
    '''The agent of the topic of the private chat, whose session gets a row
    without a transcript unless it has one, which runs in `CWD` or, while no
    session runs, nowhere.'''
    cwd = '/unused' if session.CWD is None else session.workdir(USER_ID)
    return AgentKey(db.ensure_ai_session(USER_ID, thread_id, cwd))


def agent_tools(owner: AgentKey) -> contextlib.AbstractAsyncContextManager[str]:
    '''The tools of the agent `owner`, whose directory holds no command and has
    the key of the agent as its name.'''
    return contextlib.nullcontext(f'/tools/{owner}')


@pytest.fixture
def players() -> Generator[None]:
    '''The agent `east` of the topic `EAST` and the agent `topic-32` of the
    topic `SOUTH`.'''
    db.set_ai_agent(USER_ID, EAST, '/east', 'east', None)
    db.add_ai_session(USER_ID, SOUTH, 'south', '/south')
    yield
    with db.conn:
        db.conn.execute(
            'DELETE FROM AiSession WHERE chat_id = ? AND thread_id IN (?, ?);',
            (USER_ID, EAST, SOUTH),
        )
