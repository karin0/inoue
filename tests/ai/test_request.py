import asyncio

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from claude_agent_sdk import _typeddict_to_json_schema
from telegram import Message

from inoue.ai import pages, request, widgets
from inoue.ai.chat_tools import Ref
from inoue.ai.history import record, recorded
from inoue.db import db
from inoue.env import USER_ID

from .conftest import agent_at, agent_tools

if TYPE_CHECKING:
    from inoue.ai.chat_tools import ToolResult

THREAD = 3
LINK = 'https://t.me/test_bot?startapp='
PRIVATE = {'id': USER_ID, 'type': 'private'}


def text(result: ToolResult) -> tuple[str, bool]:
    return result['content'][0]['text'], result.get('is_error', False)


def message(
    id: int, chat: dict[str, object] = PRIVATE, *, thread: int = THREAD, **fields: object
) -> Message:
    '''The message `id` of `chat`, in the topic `thread` of the private chat.'''
    if chat is PRIVATE:
        fields |= {'message_thread_id': thread, 'is_topic_message': True}
    record(m := Message.de_json({'message_id': id, 'date': 0, 'chat': chat, **fields}, None))
    return m


def linking(id: int, url: str, chat: dict[str, object] = PRIVATE) -> Message:
    entities = [{'type': 'url', 'offset': 0, 'length': len(url)}]
    return message(id, chat, text=url, entities=entities)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> tuple[AsyncMock, AsyncMock]:
    '''The requests that the tool sends to the pages and to the widgets.'''
    monkeypatch.setattr(pages.bot.bot, 'username', 'test_bot')
    monkeypatch.setattr(pages.Source, 'request', page := AsyncMock(return_value={}))
    monkeypatch.setattr(widgets, 'request', widget := AsyncMock(return_value={}))
    return page, widget


async def test_the_request_tool_sends_to_the_source_of_the_turn(
    sent: tuple[AsyncMock, AsyncMock],
):
    page, widget = sent
    source: pages.Source | Ref | None = None
    tool = request.request_tool(agent_at(THREAD), lambda: source, AsyncMock(), agent_tools)

    assert text(await tool.handler({'request': 'a'})) == (
        'No page or widget started this turn, so give a `message_id`.',
        True,
    )

    source = Ref(7)
    assert text(await tool.handler({'request': 'b'})) == ('Sent.', False)
    widget.assert_awaited_once_with(7, 'b', agent_at(THREAD), agent_tools)
    with pytest.raises(ValueError, match='The `request` of a widget is a string'):
        await tool.handler({'request': {'b': 1}})

    source = pages.Source('id', '/a.html', wait=True)
    assert text(await tool.handler({'request': {'b': 1}})) == ('Sent.', False)
    page.assert_awaited_once_with({'b': 1}, agent_at(THREAD), agent_tools)


async def test_the_request_tool_sends_to_the_linked_page_or_the_widget_of_a_message(
    sent: tuple[AsyncMock, AsyncMock],
):
    page, widget = sent
    tool = request.request_tool(agent_at(THREAD), lambda: None, AsyncMock(), agent_tools)
    message(50, widget={'html': '<p>a</p>'})
    own = db.set_ai_page('own', agent_at(THREAD), '/own.html', None)
    other = db.set_ai_page('other', agent_at(THREAD + 1), '/other.html', None)
    linking(51, f'{LINK}{own}')
    linking(52, f'{LINK}{other}')
    linking(53, 'https://example.com/')
    message(54, text='a')
    # The widget of the topic of another agent.
    message(55, thread=THREAD + 1, widget={'html': '<p>b</p>'})

    # The record numbers the messages from 1.
    assert text(await tool.handler({'request': 'a', 'message_id': 1})) == ('Sent.', False)
    widget.assert_awaited_once_with(1, 'a', agent_at(THREAD), agent_tools)

    assert text(await tool.handler({'request': [1], 'message_id': 2})) == ('Sent.', False)
    page.assert_awaited_once_with([1], agent_at(THREAD), agent_tools)
    linked = recorded(Ref(2))
    assert linked is not None
    assert request._target(Ref(2), linked, agent_at(THREAD)) == pages.Source(own, '/own.html')

    for id in (3, 4, 5):
        assert text(await tool.handler({'request': 'a', 'message_id': id})) == (
            f'Message {id} links no page and has no widget.',
            True,
        )
    for id in (6, 7):
        assert text(await tool.handler({'request': 'a', 'message_id': id})) == (
            f'No message {id}.',
            True,
        )
    assert (page.await_count, widget.await_count) == (1, 1)


async def test_the_request_tool_takes_the_id_of_the_widget_of_another_agent_that_started_the_turn(
    sent: tuple[AsyncMock, AsyncMock],
):
    _, widget = sent
    message(55, thread=THREAD + 1, widget={'html': '<p>b</p>'})
    tool = request.request_tool(agent_at(THREAD), lambda: Ref(1), AsyncMock(), agent_tools)
    assert text(await tool.handler({'request': 'a', 'message_id': 1})) == ('Sent.', False)
    widget.assert_awaited_once_with(1, 'a', agent_at(THREAD), agent_tools)


async def test_the_request_tool_reads_only_the_channels_of_its_agent(
    sent: tuple[AsyncMock, AsyncMock],
):
    page, _ = sent
    tool = request.request_tool(agent_at(THREAD), lambda: None, AsyncMock(), agent_tools)
    group = {'id': -100, 'type': 'supergroup'}
    db.join_ai_channel(-100, 0, agent_at(THREAD + 1))
    linking(60, f'{LINK}{db.set_ai_page("own", agent_at(THREAD), "/own.html", None)}', group)
    assert text(await tool.handler({'request': 'a', 'message_id': 1})) == (
        'No message 1.',
        True,
    )
    db.join_ai_channel(-100, 0, agent_at(THREAD))
    assert text(await tool.handler({'request': 'a', 'message_id': 1})) == ('Sent.', False)
    page.assert_awaited_once()


async def test_the_request_tool_starts_the_turns_of_the_notified_agents(
    sent: tuple[AsyncMock, AsyncMock],
):
    page, widget = sent
    source: pages.Source | Ref = Ref(7)
    tool = request.request_tool(agent_at(THREAD), lambda: source, turn := AsyncMock(), agent_tools)
    widget.return_value = {5: 'yours', 6: 'wait'}
    await tool.handler({'request': 'a'})
    await asyncio.sleep(0)
    assert [c.args for c in turn.await_args_list] == [(5, 'yours', 7), (6, 'wait', 7)]

    turn.reset_mock()
    source = pages.Source('id', '/a.html', wait=True)
    page.return_value = {5: 'yours'}
    await tool.handler({'request': 1})
    await asyncio.sleep(0)
    # The request of the requester ended the wait of the page.
    assert [c.args for c in turn.await_args_list] == [(5, 'yours', pages.Source('id', '/a.html'))]


def test_the_schema_of_the_request_tool_takes_a_json_value():
    schema = _typeddict_to_json_schema(request.RequestArgs)
    assert schema['required'] == ['request']
    assert [t['type'] for t in schema['properties']['request']['anyOf']] == [
        'string',
        'integer',
        'number',
        'boolean',
        'array',
        'object',
    ]
