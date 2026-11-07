import asyncio
import json
import uuid

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Message
from telethon.tl.functions.messages import GetForumTopicsRequest
from telethon.tl.types import (
    ForumTopic,
    ForumTopicDeleted,
    InputPeerUser,
    MessageActionTopicCreate,
    MessageReplyHeader,
    PeerNotifySettings,
    PeerUser,
    User,
)
from telethon.tl.types.messages import ForumTopics

from inoue.ai import chat_tools, mtproto, peers
from inoue.db import db

if TYPE_CHECKING:
    from collections.abc import Callable

    from claude_agent_sdk import SdkMcpTool

PEER = InputPeerUser(9, 0)


def message(id: int, text: str, edited: int | None = None) -> MagicMock:
    return MagicMock(
        id=id,
        date=None,
        edit_date=edited,
        sender=None,
        sender_id=9,
        reply_to=None,
        file=None,
        media=None,
        action=None,
        rich_message=None,
        message=text,
    )


POSTED = datetime(2026, 11, 7, 12, 27, tzinfo=UTC)


def posted() -> MagicMock:
    '''The message 10 that a post sends, which Telegram dates.'''
    m = message(10, 'hi')
    m.date = POSTED
    return m


class Owner:
    '''The private chat of the owner with the bot, which records each request
    for a grant, and the buttons that answer it.'''

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.requests: list[MagicMock] = []
        monkeypatch.setattr(peers.bot, 'send_message', self._send)

    async def _send(self, _chat_id: int, text: str, **kwargs: Any) -> MagicMock:
        m = MagicMock(spec=Message, text=text, edit_text=AsyncMock(), **kwargs)
        self.requests.append(m)
        return m

    async def press(self, request: MagicMock, label: str) -> MagicMock:
        '''Presses the button `label` of `request`, and returns the query.'''
        markup = request.edit_text.call_args.kwargs['reply_markup'] if label == 'Revoke' else None
        markup = markup or request.reply_markup
        [button] = [b for b in markup.inline_keyboard[0] if b.text == label]
        _, action, n = button.callback_data.split('_')
        query = MagicMock(answer=AsyncMock(), message=request)
        await peers.handle_grant(query, action, int(n))
        return query


@pytest.fixture
def owner(monkeypatch: pytest.MonkeyPatch) -> Owner:
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    monkeypatch.setattr(chat_tools.bot.bot, 'first_name', 'Inoue')
    return Owner(monkeypatch)


def tools(client: MagicMock, session_id: str | None = None) -> dict[str, SdkMcpTool[Any]]:
    reader = object.__new__(mtproto.Mtproto)
    reader.client = client
    client.get_input_entity = AsyncMock(return_value=PEER)
    client.get_entity = AsyncMock(return_value=User(9, first_name='Over', username='over_bot'))
    p = peers.Peers(reader, '/ai', session_id or str(uuid.uuid4()), 0)
    return {t.name: t for t in cast('list[SdkMcpTool[Any]]', p.tools())}


async def until(cond: Callable[[], object]):
    for _ in range(100):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError('never')


def texts(result: dict[str, Any], field: str | None = None) -> list[str]:
    data = json.loads(result['content'][0]['text'])
    return [m.get('text') for m in (data if field is None else data[field])]


async def test_a_chat_is_read_only_once_the_owner_allows_it(owner: Owner):
    client = MagicMock(get_messages=AsyncMock(return_value=[message(2, 'b'), message(1, 'a')]))
    read = tools(client)['read']
    call = asyncio.ensure_future(read.handler({'chat': 'over_bot', 'topic': 5}))
    await until(lambda: owner.requests)
    [request] = owner.requests
    assert request.text == 'Inoue asks to read and post as you in Over (@over_bot), topic 5.'
    client.get_messages.assert_not_called()
    await owner.press(request, 'Allow')
    assert texts(await call) == ['a', 'b']
    assert client.get_messages.call_args.kwargs['reply_to'] == 5
    assert request.edit_text.call_args.args == (f'{request.text}\n\nAllowed.',)
    # The grant lasts for the session.
    await read.handler({'chat': 'over_bot', 'topic': 5})
    assert len(owner.requests) == 1


async def test_a_denied_request_reads_nothing(owner: Owner):
    client = MagicMock(get_messages=AsyncMock())
    call = asyncio.ensure_future(tools(client)['read'].handler({'chat': 'over_bot'}))
    await until(lambda: owner.requests)
    await owner.press(owner.requests[0], 'Deny')
    with pytest.raises(ValueError, match='denied'):
        await call
    client.get_messages.assert_not_called()


async def test_a_request_expires_unanswered(owner: Owner, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(peers, 'GRANT_SECS', 0)
    with pytest.raises(ValueError, match='in time'):
        await tools(MagicMock())['read'].handler({'chat': 'over_bot'})
    query = await owner.press(owner.requests[0], 'Allow')
    query.answer.assert_awaited_once_with('The request has expired.')


async def test_a_revoked_grant_is_asked_for_again(owner: Owner):
    client = MagicMock(get_messages=AsyncMock(return_value=[]))
    read = tools(client)['read']
    call = asyncio.ensure_future(read.handler({'chat': 'over_bot'}))
    await until(lambda: owner.requests)
    await owner.press(owner.requests[0], 'Allow')
    await call
    await owner.press(owner.requests[0], 'Revoke')
    assert owner.requests[0].edit_text.call_args.args[0].endswith('\n\nRevoked.')
    call = asyncio.ensure_future(read.handler({'chat': 'over_bot'}))
    await until(lambda: len(owner.requests) == 2)
    call.cancel()


async def test_the_grant_of_a_forum_without_a_topic_says_that_it_covers_every_topic(
    owner: Owner,
):
    client = MagicMock(get_messages=AsyncMock(return_value=[]))
    read = tools(client)['read']
    client.get_entity.return_value = User(
        9, first_name='Over', username='over_bot', bot_forum_view=True
    )
    call = asyncio.ensure_future(read.handler({'chat': 'over_bot'}))
    await until(lambda: owner.requests)
    assert owner.requests[0].text == (
        'Inoue asks to read and post as you in Over (@over_bot), all of its topics.'
    )
    call.cancel()


def in_topic(m: MagicMock, header: MessageReplyHeader) -> MagicMock:
    m.reply_to = header
    return m


async def test_a_read_outside_a_topic_shows_the_topic_of_each_message():
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 0)
    created = message(5, '')
    created.action = MessageActionTopicCreate('Plans', 0)
    msgs = [
        message(9, 'outside'),
        in_topic(
            message(8, 'reply'),
            MessageReplyHeader(forum_topic=True, reply_to_msg_id=6, reply_to_top_id=5),
        ),
        in_topic(message(6, 'first'), MessageReplyHeader(forum_topic=True, reply_to_msg_id=5)),
        created,
    ]
    client = MagicMock(get_messages=AsyncMock(return_value=msgs))
    read = tools(client, sid)['read']
    entries = json.loads((await read.handler({'chat': 'over_bot'}))['content'][0]['text'])
    assert [e.get('topic') for e in entries] == [5, 5, 5, None]
    entries = json.loads(
        (await read.handler({'chat': 'over_bot', 'topic': 5}))['content'][0]['text']
    )
    assert [e.get('topic') for e in entries] == [None] * 4


def forum_topic(id: int, title: str, top: int) -> ForumTopic:
    return ForumTopic(
        id, None, PeerUser(9), title, 0, top, 0, 0, 0, 0, 0, 0, PeerUser(9), PeerNotifySettings()
    )


async def test_topics_lists_the_latest_active_topics_with_their_last_messages():
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 0)
    topics = [
        forum_topic(5, 'Pla\u200bns', 12),
        ForumTopicDeleted(3),
        forum_topic(1, 'General', 11),
    ]
    client = AsyncMock(return_value=ForumTopics(3, topics, [], [], [], 0))
    client.get_messages = AsyncMock(return_value=[message(12, 'latest'), None])
    result = await tools(client, sid)['read'].handler(
        {'chat': 'over_bot', 'topics': True, 'query': 'p', 'limit': 2}
    )
    [request] = client.call_args.args
    assert isinstance(request, GetForumTopicsRequest)
    assert (request.peer, request.limit, request.q) == (PEER, 2, 'p')
    assert client.get_messages.call_args.kwargs['ids'] == [12, 11]
    entries = json.loads(result['content'][0]['text'])
    assert [(e['id'], e['title'], e['last'] and e['last']['text']) for e in entries] == [
        (5, 'Plans', 'latest'),
        (1, 'General', None),
    ]


@pytest.mark.parametrize(
    'args',
    [
        {'chat': 'over_bot', 'topic': 5, 'topics': True},
        {'chat': 'over_bot', 'topics': True, 'before_id': 3},
    ],
)
async def test_topics_lists_the_topics_of_a_whole_chat(args: dict[str, object]):
    client = MagicMock()
    with pytest.raises(ValueError, match='topics'):
        await tools(client)['read'].handler(args)
    client.get_input_entity.assert_not_called()


def test_a_grant_of_a_topic_covers_only_that_topic_and_one_of_the_chat_every_topic():
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 5)
    assert [db.has_ai_grant(sid, 9, t) for t in (5, 6, 0)] == [True, False, False]
    assert not db.has_ai_grant(str(uuid.uuid4()), 9, 5)
    db.add_ai_grant(sid, 9, 0)
    assert [db.has_ai_grant(sid, 9, t) for t in (5, 6, 0)] == [True, True, True]


def test_clearing_a_session_drops_its_grants():
    sid = str(uuid.uuid4())
    db.add_ai_session(1, 2, sid, '/ai')
    db.add_ai_grant(sid, 9, 0)
    assert db.clear_ai_session(1, 2, '/ai')
    assert not db.has_ai_grant(sid, 9, 0)
    assert db.get_ai_session(1, 2) == (None, '/ai', None)
    assert not db.clear_ai_session(1, 2, '/ai')


async def test_post_returns_the_replies_once_the_chat_is_quiet(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    monkeypatch.setattr(peers, 'POLL_SECS', 0)
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 5)
    polls = [
        [],
        [message(11, '…')],
        [message(11, 'answer', edited=1)],
        [message(12, 'more'), message(11, 'answer', edited=1)],
    ]
    client = MagicMock(
        send_message=AsyncMock(return_value=posted()),
        get_messages=AsyncMock(side_effect=lambda *_, **__: polls.pop(0) if polls else last),
    )
    last = [message(12, 'more'), message(11, 'answer', edited=1)]
    result = await tools(client, sid)['post'].handler(
        {'chat': 'over_bot', 'topic': 5, 'text': 'hi', 'wait': 0}
    )
    # Telethon would parse the text as Markdown.
    assert client.send_message.call_args.kwargs == {'reply_to': 5, 'parse_mode': None}
    assert client.get_messages.call_args.kwargs | {'limit': 0} == {
        'limit': 0,
        'min_id': 10,
        'reply_to': 5,
    }
    assert texts(result, 'replies') == ['answer', 'more']
    assert json.loads(result['content'][0]['text'])['sent'] == {
        'id': 10,
        'date': chat_tools.stamp(POSTED),
    }


async def test_post_stops_waiting_at_its_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    monkeypatch.setattr(peers, 'POLL_SECS', 0)
    monkeypatch.setattr(peers, 'WAIT_LIMIT', 0)
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 0)
    client = MagicMock(send_message=AsyncMock(return_value=posted()))
    result = await tools(client, sid)['post'].handler({'chat': 'over_bot', 'text': 'hi', 'wait': 5})
    assert json.loads(result['content'][0]['text'])['timed_out']
    assert client.send_message.call_args.kwargs['reply_to'] is None


@pytest.mark.parametrize(
    'args',
    [
        {'chat': 'over_bot'},
        {'chat': 'over_bot', 'text': ''},
        {'chat': 'x', 'sticker': 'a/1', 'text': 'b'},
    ],
)
async def test_post_needs_one_kind_of_content(args: dict[str, object]):
    client = MagicMock()
    with pytest.raises(ValueError, match='Give'):
        await tools(client)['post'].handler(args)
    client.get_input_entity.assert_not_called()


async def test_read_searches_no_topic():
    client = MagicMock()
    with pytest.raises(ValueError, match='only outside a topic'):
        await tools(client)['read'].handler({'chat': 'over_bot', 'topic': 5, 'query': 'q'})
    client.get_input_entity.assert_not_called()


@pytest.mark.parametrize(
    ('header', 'allowed'),
    [
        (MessageReplyHeader(forum_topic=True, reply_to_msg_id=5), True),
        (MessageReplyHeader(forum_topic=True, reply_to_msg_id=8, reply_to_top_id=5), True),
        (MessageReplyHeader(forum_topic=True, reply_to_msg_id=6), False),
        (MessageReplyHeader(forum_topic=True, reply_to_msg_id=5, reply_to_top_id=6), False),
        (None, False),
    ],
)
async def test_a_post_in_a_topic_replies_only_within_it(
    monkeypatch: pytest.MonkeyPatch, header: MessageReplyHeader | None, allowed: bool
):
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    sid = str(uuid.uuid4())
    db.add_ai_grant(sid, 9, 5)
    target = message(9, 'x')
    target.reply_to = header
    client = MagicMock(
        send_message=AsyncMock(return_value=posted()),
        get_messages=AsyncMock(return_value=target),
    )
    post = tools(client, sid)['post'].handler(
        {'chat': 'over_bot', 'topic': 5, 'reply_to': 9, 'text': 'hi'}
    )
    if allowed:
        await post
        assert client.send_message.call_args.kwargs['reply_to'] == 9
    else:
        with pytest.raises(ValueError, match='outside topic 5'):
            await post
        client.send_message.assert_not_called()
