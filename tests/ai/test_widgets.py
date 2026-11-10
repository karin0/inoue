import asyncio
import sys

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from telegram import Message
from telegram.error import BadRequest

from bot import widget
from inoue.ai import shell, widgets
from inoue.ai.history import entry, record, recorded
from inoue.db import db
from inoue.env import USER_ID

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

WIDGET = 50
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
    monkeypatch.setattr(widget.bot, 'do_api_request', request := AsyncMock(return_value=True))
    return request


@pytest.fixture
def notified(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, str]]:
    notified: list[tuple[int, int, str]] = []
    monkeypatch.setattr(widgets, 'pass_notify', lambda *args: notified.append(args))
    return notified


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


def answer(request: str, data: str | None) -> tuple[str, dict[str, object]]:
    return 'answerWidgetQuery', {'widget_query_id': f'q-{request}', 'data': data}


def edit(data: str) -> tuple[str, dict[str, object]]:
    return 'editMessageWidgetData', {'chat_id': USER_ID, 'message_id': WIDGET, 'chat_data': data}


@pytest.mark.usefixtures('handler')
async def test_requests_write_the_chat_data_one_at_a_time_and_get_their_results(
    requests: AsyncMock, notified: list[tuple[int, int, str]]
):
    await asyncio.gather(
        widgets.handle_widget_query(query('a')), widgets.handle_widget_query(query('b'))
    )
    assert calls(requests) == [edit('1'), answer('a', 'a:1'), edit('2'), answer('b', 'b:2')]
    m = recorded(WIDGET)
    assert m is not None
    assert m.api_kwargs['widget'] == {'html': '<p>a</p>', 'chat_data': '2'}
    assert (await entry(m))['widget'] == {'data': '2'}
    assert notified == [(THREAD, WIDGET, 'two')]


async def test_a_request_that_keeps_the_chat_data_edits_nothing(
    handler: Path, requests: AsyncMock, notified: list[tuple[int, int, str]]
):
    handler.write_text(f'#!{sys.executable}\nimport sys\nprint(\'{{"data": "", "result": "x"}}\')')
    await widgets.handle_widget_query(query())
    assert calls(requests) == [answer('tap', 'x')]
    assert notified == []


async def test_an_empty_chat_data_clears_it(handler: Path, requests: AsyncMock):
    record(widget_message('5'))
    handler.write_text(f'#!{sys.executable}\nprint(\'{{"data": ""}}\')')
    await widgets.handle_widget_query(query())
    assert calls(requests) == [edit(''), answer('tap', None)]
    m = recorded(WIDGET)
    assert m is not None
    assert m.api_kwargs['widget'] == {'html': '<p>a</p>'}


@pytest.mark.parametrize(
    ('script', 'reason'),
    [
        ('import sys\nprint("boom", file=sys.stderr)\nsys.exit(1)', 'exit status 1\nboom'),
        ('print("nope")', 'JSONDecodeError'),
        ('print(\'{"data": 1}\')', 'Invalid output'),
        ('print(\'{"date": "1"}\')', 'Invalid output'),
    ],
)
async def test_a_failed_request_writes_nothing_and_gets_an_answer_without_a_result(
    handler: Path,
    requests: AsyncMock,
    notified: list[tuple[int, int, str]],
    caplog: pytest.LogCaptureFixture,
    script: str,
    reason: str,
):
    handler.write_text(f'#!{sys.executable}\n{script}')
    await widgets.handle_widget_query(query())
    assert calls(requests) == [answer('tap', None)]
    assert f'widget: {WIDGET}: ' in caplog.text
    assert reason in caplog.text
    assert notified == []


@pytest.mark.usefixtures('handler')
async def test_a_request_whose_chat_data_telegram_refuses_gets_an_answer_without_a_result(
    requests: AsyncMock, notified: list[tuple[int, int, str]], caplog: pytest.LogCaptureFixture
):
    async def request(endpoint: str, _: dict[str, object]) -> bool:
        if endpoint == 'editMessageWidgetData':
            raise BadRequest('Data is too long')
        return True

    requests.side_effect = request
    await widgets.handle_widget_query(query())
    assert calls(requests) == [edit('1'), answer('tap', None)]
    assert 'Data is too long' in caplog.text
    m = recorded(WIDGET)
    assert m is not None
    assert 'chat_data' not in m.api_kwargs['widget']


@pytest.mark.usefixtures('handler')
async def test_a_request_from_another_user_or_widget_runs_nothing(requests: AsyncMock):
    with pytest.raises(ValueError, match='Unknown widget query'):
        await widgets.handle_widget_query(query(sender=USER_ID + 1))
    with pytest.raises(ValueError, match='Unknown widget query'):
        await widgets.handle_widget_query({**query(), 'message_id': WIDGET + 1})
    assert calls(requests) == []


@pytest.mark.usefixtures('handler')
def test_a_deleted_message_drops_the_on_request_of_its_widget():
    assert db.ai_widget(USER_ID, WIDGET) is not None
    db.delete_message(USER_ID, WIDGET)
    assert db.ai_widget(USER_ID, WIDGET) is None
