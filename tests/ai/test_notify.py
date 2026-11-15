import pytest

from inoue.ai import notify, remote

from .conftest import EAST, SOUTH

OWNER = 3

pytestmark = pytest.mark.usefixtures('players')


FAR = remote.Remote(900, 'far')


@pytest.fixture(autouse=True)
def _left(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(notify, '_left', {})
    monkeypatch.setattr(remote, 'bots', {900: remote.Bot(900, 'Other_Bot', 'Other')})


def test_a_string_is_for_the_owner_and_an_object_for_the_agents_of_its_ids():
    assert notify.texts(None, OWNER) == {}
    assert notify.texts('a', OWNER) == {OWNER: 'a'}
    assert notify.texts({'east': 'a', 'topic-32': 'b'}, OWNER) == {EAST: 'a', SOUTH: 'b'}
    assert notify.texts({}, OWNER) == {}
    assert notify.texts({'east': 'a', 'far@other_bot': 'b'}, OWNER) == {EAST: 'a', FAR: 'b'}


@pytest.mark.parametrize(
    'value', [1, ['east'], {'east': 1}, {'west': 'a'}, {'topic-31': 'a'}, {'far@nobody': 'a'}]
)
def test_another_notify_is_invalid(value: object):
    with pytest.raises(ValueError, match='Invalid notify'):
        notify.texts(value, OWNER)


def test_a_request_of_an_agent_tells_its_id():
    assert notify.requester(None) == {}
    assert notify.requester(EAST) == {'agent': 'east'}
    assert notify.requester(SOUTH) == {'agent': 'topic-32'}
    assert notify.requester(FAR) == {'agent': 'far@Other_Bot'}


def test_the_requests_of_agents_start_a_limited_number_of_turns_of_other_agents(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(notify, 'WAKES', 3)
    woken: dict[notify.Agent, str] = {EAST: 'a', SOUTH: 'b'}
    # The turn of the requester is none of them.
    for _ in range(3):
        notify.admit(50, EAST)
        assert notify.started(50, woken, EAST) == {SOUTH: 'b'}
    with pytest.raises(ValueError, match='the 3 turns of other agents'):
        notify.admit(50, EAST)
    # Each widget and each page counts its own.
    notify.admit('page', EAST)
    assert notify.started('page', woken, OWNER) == woken
    notify.admit('page', EAST)
    assert notify.started('page', woken, OWNER) == woken
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit('page', SOUTH)

    notify.admit(50, None)
    notify.admit(50, EAST)
    # A request of an agent of another bot counts like the others.
    assert notify.started(50, {FAR: 'a', EAST: 'b'}, FAR) == {EAST: 'b'}
    assert notify.started(50, {FAR: 'a', EAST: 'b'}, EAST) == {FAR: 'a'}
    notify.admit(50, FAR)
    assert notify.started(50, woken, FAR) == woken
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit(50, FAR)
    with pytest.raises(ValueError, match='the 3 turns'):
        notify.admit('page', SOUTH)
