import json

from unittest.mock import AsyncMock

import pytest

from inoue.ai import notify, remote
from inoue.ai.agents import agents_tool
from inoue.ai.chat_tools import strict
from inoue.db import db
from inoue.env import USER_ID

from .conftest import EAST, SOUTH, agent_at

OWNER = 3

pytestmark = pytest.mark.usefixtures('players')


FAR = remote.Remote(900, 'far')


@pytest.fixture(autouse=True)
def _left(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(notify, '_left', {})
    monkeypatch.setattr(remote, 'bots', {900: remote.Bot(900, 'Other_Bot', 'Other')})


def test_a_string_is_for_the_owner_and_an_object_for_the_agents_of_its_ids():
    owner, east = agent_at(OWNER), agent_at(EAST)
    assert notify.texts(None, owner) == {}
    assert notify.texts('a', owner) == {owner: 'a'}
    assert notify.texts({'east': 'a', 'topic-32': 'b'}, owner) == {east: 'a', agent_at(SOUTH): 'b'}
    assert notify.texts({}, owner) == {}
    assert notify.texts({'east': 'a', 'far@other_bot': 'b'}, owner) == {east: 'a', FAR: 'b'}


@pytest.mark.parametrize(
    'value', [1, ['east'], {'east': 1}, {'west': 'a'}, {'topic-31': 'a'}, {'far@nobody': 'a'}]
)
def test_another_notify_is_invalid(value: object):
    with pytest.raises(ValueError, match='Invalid notify'):
        notify.texts(value, agent_at(OWNER))


async def test_the_agents_tool_lists_the_open_agents_that_a_notify_takes(
    monkeypatch: pytest.MonkeyPatch,
):
    db.set_ai_agent_name(agent_at(SOUTH), 'South')
    remote_agents = [{'id': 'far', 'name': 'Far'}, {'id': 'near'}]
    monkeypatch.setattr(remote, 'call', call := AsyncMock(return_value=remote_agents))
    tool = agents_tool(agent_at(OWNER), lambda: [agent_at(SOUTH), agent_at(EAST)])
    listed = json.loads((await tool.handler({}))['content'][0]['text'])
    # An agent without a name has none here.
    assert listed == [
        {'id': 'east'},
        {'id': 'topic-32', 'name': 'South'},
        {'id': 'far@Other_Bot', 'name': 'Far'},
        {'id': 'near@Other_Bot'},
    ]
    call.assert_awaited_once_with(900, 'agents', {}, by='topic-3')
    ids = [a['id'] for a in listed]
    assert len(notify.texts(dict.fromkeys(ids, 'a'), agent_at(OWNER))) == len(ids)


@pytest.mark.parametrize(
    ('found', 'listed'),
    [
        (ValueError('The bot @Other_Bot did not answer within 60 seconds.'), []),
        ({'id': 'far'}, []),
        (
            [{'id': 'far', 'role': 'x'}, {'id': 1}, {'id': 'near', 'name': 2}, {'id': 'ok'}],
            ['ok'],
        ),
    ],
)
async def test_the_agents_tool_leaves_out_and_logs_what_another_bot_fails_to_give(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    found: object,
    listed: list[str],
):
    monkeypatch.setattr(remote, 'call', AsyncMock(side_effect=[found]))
    tool = agents_tool(agent_at(OWNER), list)
    result = json.loads((await tool.handler({}))['content'][0]['text'])
    assert [a['id'] for a in result] == [f'{a}@Other_Bot' for a in listed]
    assert caplog.records
    assert {r.levelname for r in caplog.records} == {'WARNING'}


async def test_the_agents_tool_takes_no_arguments():
    with pytest.raises(ValueError, match='The tool takes no arguments'):
        await strict(agents_tool(agent_at(OWNER), list)).handler({'a': 1})


def test_a_request_tells_its_agent_by_its_id_or_its_person_by_the_account():
    owner = notify.Person.of({'id': USER_ID, 'first_name': 'Ann', 'last_name': 'Lee'})
    assert notify.requester(owner) == {'from': {'id': USER_ID, 'name': 'Ann Lee', 'role': 'owner'}}
    visitor = notify.Person.of({'id': 77, 'first_name': 'Vis', 'username': 'vis'})
    assert notify.requester(visitor) == {'from': {'id': 77, 'name': 'Vis', 'username': 'vis'}}
    assert notify.requester(agent_at(EAST)) == {'agent': 'east'}
    assert notify.requester(agent_at(SOUTH)) == {'agent': 'topic-32'}
    assert notify.requester(FAR) == {'agent': 'far@Other_Bot'}


def test_the_requests_of_agents_start_a_limited_number_of_turns_of_other_agents(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(notify, 'WAKES', 3)
    woken: dict[notify.Agent, str] = {agent_at(EAST): 'a', agent_at(SOUTH): 'b'}
    # The turn of the requester is none of them.
    for _ in range(3):
        notify.admit(50, agent_at(EAST))
        assert notify.started(50, woken, agent_at(EAST)) == {agent_at(SOUTH): 'b'}
    with pytest.raises(ValueError, match='the 3 turns of other agents'):
        notify.admit(50, agent_at(EAST))
    # Each page and each widget counts its own.
    notify.admit('page', agent_at(EAST))
    assert notify.started('page', woken, agent_at(OWNER)) == woken
    notify.admit('page', agent_at(EAST))
    assert notify.started('page', woken, agent_at(OWNER)) == woken
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit('page', agent_at(SOUTH))

    notify.admit(50, notify.Person(USER_ID, None, None))
    notify.admit(50, agent_at(EAST))
    # A request of an agent of another bot counts like the others.
    assert notify.started(50, {FAR: 'a', agent_at(EAST): 'b'}, FAR) == {agent_at(EAST): 'b'}
    assert notify.started(50, {FAR: 'a', agent_at(EAST): 'b'}, agent_at(EAST)) == {FAR: 'a'}
    notify.admit(50, FAR)
    assert notify.started(50, woken, FAR) == woken
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit(50, FAR)
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit('page', agent_at(SOUTH))
