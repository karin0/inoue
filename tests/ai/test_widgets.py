import asyncio
import sys

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from telegram import Message
from telegram.error import BadRequest

from bot import widget
from inoue.ai import notify, shell, widgets
from inoue.ai.chat_tools import Ref
from inoue.ai.history import entry, record, recorded
from inoue.db import db
from inoue.env import USER_ID

from .conftest import EAST, SOUTH, agent_at, agent_tools

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

WIDGET = 50
# The id that the record gives the message of the widget, which `handler`
# records first.
REF = Ref(1)
THREAD = 3
# Counts the requests in its chat data, answers each with the request and the
# count, and notifies on the second.
COUNTER = '''
import json, sys
q = json.load(sys.stdin)
n = int(q['data'] or 0) + 1
out = {'data': str(n), 'result': f"{q['request']}:{n}"}
if n == 2:
    out['notify'] = 'two'
print(json.dumps(out))
'''


def widget_message(data: str | None) -> Message:
    '''The widget that the agent of the topic `THREAD` sent with `data`.'''
    agent_at(THREAD)
    fields: dict[str, object] = {'html': '<p>a</p>'}
    if data is not None:
        fields['chat_data'] = data
    return Message.de_json(
        {
            'message_id': WIDGET,
            'date': 0,
            'chat': {'id': USER_ID, 'type': 'private'},
            'from': {'id': 7, 'is_bot': True, 'first_name': 'Bot'},
            'message_thread_id': THREAD,
            'is_topic_message': True,
            'widget': fields,
        },
        None,
    )


def query(request: str = 'tap', sender: int = USER_ID) -> dict[str, object]:
    return {
        'id': f'q-{request}',
        'from': {'id': sender, 'is_bot': False, 'first_name': 'Host'},
        'chat': {'id': USER_ID, 'type': 'private'},
        'message_id': WIDGET,
        'chat_instance': '1',
        'type': {'type': 'data'},
        'data': request,
    }


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    '''The Bot API calls of the widgets, each of which succeeds.'''
    # CI has no systemd user instance, so the handler runs without a scope.
    monkeypatch.setattr(shell, 'scope_argv', lambda _unit, _secs, command: ['bash', '-c', command])
    monkeypatch.setattr(shell, 'stop_scope', AsyncMock())
    monkeypatch.setattr(widgets, '_lock', asyncio.Lock())
    monkeypatch.setattr(notify, '_left', {})
    monkeypatch.setattr(widget.bot, 'do_api_request', request := AsyncMock(return_value=True))
    return request


@pytest.fixture
def handler(tmp_path: Path) -> Generator[Path]:
    '''The `on_request` of the recorded widget, which starts as a counter.'''
    (path := tmp_path / 'handler').write_text(f'#!{sys.executable}\n{COUNTER}')
    path.chmod(0o755)
    record(widget_message(None))
    db.add_ai_widget(USER_ID, WIDGET, str(path))
    yield path
    db.delete_message(USER_ID, WIDGET)


def calls(request: AsyncMock) -> list[tuple[str, dict[str, object]]]:
    return [(c.args[0], c.args[1]) for c in request.await_args_list]


def answered(request: str, data: str | None) -> tuple[str, dict[str, object]]:
    return 'answerWidgetQuery', {'widget_query_id': f'q-{request}', 'data': data}


def edit(data: str) -> tuple[str, dict[str, object]]:
    return 'editMessageWidgetData', {'chat_id': USER_ID, 'message_id': WIDGET, 'chat_data': data}


@pytest.mark.usefixtures('handler')
async def test_requests_write_the_chat_data_one_at_a_time_and_get_their_results(
    requests: AsyncMock,
):
    notified = await asyncio.gather(
        widgets.answer(query('a'), agent_tools), widgets.answer(query('b'), agent_tools)
    )
    assert calls(requests) == [edit('1'), answered('a', 'a:1'), edit('2'), answered('b', 'b:2')]
    m = recorded(REF)
    assert m is not None
    assert m.api_kwargs['widget'] == {'html': '<p>a</p>', 'chat_data': '2'}
    assert (await entry(m, agent_at(THREAD)))['widget'] == {'data': '2'}
    assert notified == [(REF, {}), (REF, {agent_at(THREAD): 'two'})]


async def test_the_on_request_of_a_widget_runs_with_the_tools_of_the_agent_of_its_topic(
    handler: Path, requests: AsyncMock
):
    handler.write_text(
        f'#!{sys.executable}\nimport json, os, sys\n'
        'first = os.environ["PATH"].split(os.pathsep)[0]\n'
        'print(json.dumps({"data": f"{json.load(sys.stdin)[\'request\']} {first}"}))'
    )
    await widgets.answer(query(), agent_tools)
    await widgets.request(REF, 'a', agent_at(EAST), agent_tools)
    tools = f'/tools/{agent_at(THREAD)}'
    assert calls(requests) == [edit(f'tap {tools}'), answered('tap', None), edit(f'a {tools}')]


async def test_a_request_that_keeps_the_chat_data_edits_nothing(handler: Path, requests: AsyncMock):
    handler.write_text(f'#!{sys.executable}\nimport sys\nprint(\'{{"data": "", "result": "x"}}\')')
    assert await widgets.answer(query(), agent_tools) == (REF, {})
    assert calls(requests) == [answered('tap', 'x')]


async def test_an_empty_chat_data_clears_it(handler: Path, requests: AsyncMock):
    record(widget_message('5'))
    handler.write_text(f'#!{sys.executable}\nprint(\'{{"data": ""}}\')')
    await widgets.answer(query(), agent_tools)
    assert calls(requests) == [edit(''), answered('tap', None)]
    m = recorded(REF)
    assert m is not None
    assert m.api_kwargs['widget'] == {'html': '<p>a</p>'}


@pytest.mark.parametrize(
    ('script', 'reason'),
    [
        ('import sys\nprint("boom", file=sys.stderr)\nsys.exit(1)', 'exit status 1\nboom'),
        ('print("nope")', 'JSONDecodeError'),
        ('print(\'{"data": 1}\')', 'Invalid output'),
        ('print(\'{"date": "1"}\')', 'Invalid output'),
        ('print(\'{"data": "1", "notify": {"west": "a"}}\')', 'Invalid notify'),
    ],
)
async def test_a_failed_request_writes_nothing_and_gets_an_answer_without_a_result(
    handler: Path,
    requests: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    script: str,
    reason: str,
):
    handler.write_text(f'#!{sys.executable}\n{script}')
    assert await widgets.answer(query(), agent_tools) == (REF, {})
    assert calls(requests) == [answered('tap', None)]
    assert f'widget: {REF}: ' in caplog.text
    assert reason in caplog.text


@pytest.mark.usefixtures('handler')
async def test_a_request_whose_chat_data_telegram_refuses_gets_an_answer_without_a_result(
    requests: AsyncMock, caplog: pytest.LogCaptureFixture
):
    async def request(endpoint: str, _: dict[str, object]) -> bool:
        if endpoint == 'editMessageWidgetData':
            raise BadRequest('Data is too long')
        return True

    requests.side_effect = request
    await widgets.answer(query(), agent_tools)
    assert calls(requests) == [edit('1'), answered('tap', None)]
    assert 'Data is too long' in caplog.text
    m = recorded(REF)
    assert m is not None
    assert 'chat_data' not in m.api_kwargs['widget']


@pytest.mark.usefixtures('handler')
async def test_a_request_from_another_user_or_widget_runs_nothing(requests: AsyncMock):
    with pytest.raises(ValueError, match='Unknown widget query'):
        await widgets.answer(query(sender=USER_ID + 1), agent_tools)
    with pytest.raises(ValueError, match='Unknown widget query'):
        await widgets.answer({**query(), 'message_id': WIDGET + 1}, agent_tools)
    assert calls(requests) == []


@pytest.mark.usefixtures('handler')
async def test_the_edit_tool_replaces_the_chat_data_after_a_running_request(requests: AsyncMock):
    tool = widgets.edit_tool(agent_at(THREAD))
    await asyncio.gather(
        widgets.answer(query('a'), agent_tools), tool.handler({'message_id': REF, 'data': '9'})
    )
    assert calls(requests) == [edit('1'), answered('a', 'a:1'), edit('9')]
    m = recorded(REF)
    assert m is not None
    assert m.api_kwargs['widget'] == {'html': '<p>a</p>', 'chat_data': '9'}


# Writes the requester into the chat data, and notifies the agents `east` and
# `topic-32`.
TABLE = '''
import json, sys
q = json.load(sys.stdin)
by = q['agent'] if 'agent' in q else f"{q['from']['name']} {q['from']['role']}"
data = f"{by}:{q['request']}"
print(json.dumps({'data': data, 'notify': {'east': 'yours', 'topic-32': 'wait'}}))
'''


@pytest.mark.usefixtures('players')
async def test_a_notify_object_is_for_the_agents_of_its_ids(handler: Path, requests: AsyncMock):
    handler.write_text(f'#!{sys.executable}\n{TABLE}')
    assert await widgets.answer(query(), agent_tools) == (
        REF,
        {agent_at(EAST): 'yours', agent_at(SOUTH): 'wait'},
    )
    assert calls(requests) == [edit('Host owner:tap'), answered('tap', None)]


@pytest.mark.usefixtures('players')
async def test_a_request_of_an_agent_tells_its_id_and_notifies_the_other_agents(
    handler: Path, requests: AsyncMock
):
    handler.write_text(f'#!{sys.executable}\n{TABLE}')
    assert await widgets.request(REF, 'a', agent_at(EAST), agent_tools) == {agent_at(SOUTH): 'wait'}
    assert await widgets.request(REF, 'b', agent_at(SOUTH), agent_tools) == {
        agent_at(EAST): 'yours'
    }
    assert calls(requests) == [edit('east:a'), edit('topic-32:b')]


@pytest.mark.usefixtures('handler')
async def test_a_request_of_the_owning_agent_writes_the_chat_data_and_starts_no_turn(
    requests: AsyncMock,
):
    assert await widgets.request(REF, 'a', agent_at(THREAD), agent_tools) == {}
    # The second request of the counter notifies.
    assert await widgets.request(REF, 'b', agent_at(THREAD), agent_tools) == {}
    assert calls(requests) == [edit('1'), edit('2')]
    with pytest.raises(ValueError, match='takes no requests'):
        await widgets.request(Ref(REF + 1), 'a', agent_at(THREAD), agent_tools)


@pytest.mark.usefixtures('players')
async def test_the_requests_of_agents_run_until_they_started_every_turn_that_they_may(
    handler: Path, requests: AsyncMock, monkeypatch: pytest.MonkeyPatch
):
    handler.write_text(f'#!{sys.executable}\n{TABLE}')
    monkeypatch.setattr(notify, 'WAKES', 2)
    await widgets.request(REF, 'a', agent_at(EAST), agent_tools)
    await widgets.request(REF, 'b', agent_at(SOUTH), agent_tools)
    with pytest.raises(ValueError, match='the 2 turns of other agents'):
        await widgets.request(REF, 'c', agent_at(EAST), agent_tools)
    assert calls(requests) == [edit('east:a'), edit('topic-32:b')]
    # A request of the owner lets them go on.
    await widgets.answer(query(), agent_tools)
    assert await widgets.request(REF, 'd', agent_at(EAST), agent_tools) == {agent_at(SOUTH): 'wait'}


async def test_a_failed_request_of_the_agent_keeps_the_chat_data(
    handler: Path, requests: AsyncMock
):
    handler.write_text(f'#!{sys.executable}\nimport sys\nsys.exit("boom")')
    with pytest.raises(ValueError, match='boom'):
        await widgets.request(REF, 'a', agent_at(THREAD), agent_tools)
    assert calls(requests) == []


@pytest.mark.usefixtures('handler')
async def test_the_edit_tool_edits_only_a_widget_whose_data_it_changes(requests: AsyncMock):
    tool = widgets.edit_tool(agent_at(THREAD))
    record(widget_message('5'))
    with pytest.raises(ValueError, match='already has this data'):
        await tool.handler({'message_id': REF, 'data': '5'})
    with pytest.raises(ValueError, match='no widget of this chat'):
        await tool.handler({'message_id': REF + 1, 'data': '5'})
    # The widget lies in the topic of another agent.
    with pytest.raises(ValueError, match='no widget of this chat'):
        await widgets.edit_tool(agent_at(THREAD + 1)).handler({'message_id': REF, 'data': '6'})
    record(
        Message.de_json(
            {'message_id': WIDGET + 2, 'date': 0, 'chat': {'id': USER_ID, 'type': 'private'}},
            None,
        )
    )
    with pytest.raises(ValueError, match='no widget of this chat'):
        await tool.handler({'message_id': REF + 1, 'data': '5'})
    db.delete_message(USER_ID, WIDGET + 2)
    assert calls(requests) == []


@pytest.mark.usefixtures('handler')
def test_a_deleted_message_drops_the_on_request_of_its_widget():
    assert db.ai_widget(USER_ID, WIDGET) is not None
    db.delete_message(USER_ID, WIDGET)
    assert db.ai_widget(USER_ID, WIDGET) is None
