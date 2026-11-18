import contextlib

from typing import TYPE_CHECKING

import pytest

from inoue.db import db
from inoue.env import USER_ID

if TYPE_CHECKING:
    from collections.abc import Generator

EAST = 31
SOUTH = 32


def agent_tools(owner: int) -> contextlib.AbstractAsyncContextManager[str]:
    '''The tools of the agent of the topic `owner`, whose directory holds no
    command and has the name of the topic.'''
    return contextlib.nullcontext(f'/tools/{owner}')


@pytest.fixture
def players() -> Generator[None]:
    '''The agent `east` of the topic `EAST` and the agent `topic-32` of the
    topic `SOUTH`.'''
    db.set_ai_agent(USER_ID, EAST, '/east', 'east', None)
    db.add_ai_session(USER_ID, SOUTH, 'south', '/south')
    yield
    db.delete_ai_session(USER_ID, EAST)
    db.delete_ai_session(USER_ID, SOUTH)
