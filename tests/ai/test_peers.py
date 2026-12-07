import asyncio
import itertools
import json

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import InlineKeyboardMarkup, Message
from telethon import events
from telethon.tl import patched
from telethon.tl.functions.messages import GetForumTopicsRequest, SearchRequest
from telethon.tl.types import (
    ForumTopic,
    ForumTopicDeleted,
    InputPeerUser,
    MessageActionTopicCreate,
    MessageReplyHeader,
    PeerNotifySettings,
    PeerUser,
    SendMessageCancelAction,
    SendMessageTypingAction,
    UpdateChannelUserTyping,
    User,
)
from telethon.tl.types.messages import ForumTopics, Messages

from inoue.ai import chat_tools, mtproto, peers
from inoue.ai.known import Known
from inoue.db import db
from inoue.env import USER_ID
from tests.fakes import FakeResponder

from .conftest import agent_at

if TYPE_CHECKING:
    from collections.abc import Callable

    from claude_agent_sdk import SdkMcpTool
    from telethon.tl.types import TypeMessage, TypeSendMessageAction

    from inoue.ai.chat_tools import AgentKey

PEER = InputPeerUser(9, 0)
# The topics of the agents, unique to each test since the tests share the database.
TOPICS = itertools.count(1000)


def fresh() -> AgentKey:
    '''The agent of a topic that no other test uses.'''
    return agent_at(next(TOPICS))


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
        forward=None,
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
        m = MagicMock(spec=Message, text=text, edit_reply_markup=AsyncMock(), **kwargs)
        self.requests.append(m)
        return m

    async def press(self, request: MagicMock, label: str) -> MagicMock:
        '''Presses the button `label` of `request`, and returns the query.'''
        markup = request.edit_reply_markup.call_args.args[0] if label == 'Revoke' else None
        markup = markup or request.reply_markup
        [button] = [b for b in markup.inline_keyboard[0] if b.text == label]
        _, action, *ids = button.callback_data.split('_')
        query = MagicMock(answer=AsyncMock(), edit_message_reply_markup=request.edit_reply_markup)
        await peers.handle_grant(query, action, *map(int, ids))
        return query


@pytest.fixture
def owner(monkeypatch: pytest.MonkeyPatch) -> Owner:
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    monkeypatch.setattr(chat_tools.bot.bot, 'first_name', 'Inoue')
    return Owner(monkeypatch)


def tools(
    client: MagicMock, agent: AgentKey | None = None, known: Known | None = None
) -> dict[str, SdkMcpTool[Any]]:
    '''The tools of `agent`, whose context holds `known`.'''
    held = Known((), {}, {}, None) if known is None else known

    async def context() -> Known:
        return held

    reader = object.__new__(mtproto.Mtproto)
    reader.client = client
    client.get_input_entity = AsyncMock(return_value=PEER)
    client.get_entity = AsyncMock(return_value=User(9, first_name='Over', username='over_bot'))
    p = peers.Peers(reader, '/ai', fresh() if agent is None else agent, context)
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


async def test_a_request_carries_the_name_of_the_agent_that_asks(owner: Owner):
    topic = next(TOPICS)
    assert db.set_ai_agent(USER_ID, topic, '/ai', f'claw-{topic}', 'The Claw')
    agent = agent_at(topic)
    client = MagicMock(get_messages=AsyncMock(return_value=[]))
    call = asyncio.ensure_future(tools(client, agent)['read'].handler({'chat': 'over_bot'}))
    await until(lambda: owner.requests)
    [request] = owner.requests
    assert request.text.startswith('The Claw asks to read and post as you in ')
    await owner.press(request, 'Deny')
    with pytest.raises(ValueError, match='denied'):
        await call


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
    # The buttons show the answer, and the text that the session reads stays the request.
    request.edit_text.assert_not_called()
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
    owner.requests[0].edit_reply_markup.assert_awaited_once_with()
    client.get_messages.assert_not_called()


async def test_a_request_is_answered_after_its_call_ended(
    owner: Owner, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(peers, 'GRANT_SECS', 0)
    client = MagicMock(get_messages=AsyncMock(return_value=[message(1, 'a')]))
    read = tools(client)['read']
    with pytest.raises(ValueError, match='not answered'):
        await read.handler({'chat': 'over_bot'})
    [request] = owner.requests
    request.edit_reply_markup.assert_not_called()
    query = await owner.press(request, 'Allow')
    query.answer.assert_awaited_once_with()
    assert texts(await read.handler({'chat': 'over_bot'})) == ['a']
    assert owner.requests == [request]


async def test_a_revoked_grant_is_asked_for_again(owner: Owner):
    client = MagicMock(get_messages=AsyncMock(return_value=[]))
    read = tools(client)['read']
    call = asyncio.ensure_future(read.handler({'chat': 'over_bot'}))
    await until(lambda: owner.requests)
    await owner.press(owner.requests[0], 'Allow')
    await call
    query = await owner.press(owner.requests[0], 'Revoke')
    query.edit_message_reply_markup.assert_awaited_with()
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
    agent = fresh()
    db.add_ai_grant(agent, 9, 0)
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
    read = tools(client, agent)['read']
    entries = json.loads((await read.handler({'chat': 'over_bot'}))['content'][0]['text'])
    assert [e.get('topic') for e in entries] == [5, 5, 5, None]
    entries = json.loads(
        (await read.handler({'chat': 'over_bot', 'topic': 5}))['content'][0]['text']
    )
    assert [e.get('topic') for e in entries] == [None] * 4


async def test_a_read_gives_a_note_on_a_sticker_in_full_only_while_the_context_lacks_it(
    monkeypatch: pytest.MonkeyPatch,
):
    agent = fresh()
    db.add_ai_grant(agent, 9, 0)

    def media(address: str, note: str | bool) -> dict[str, object]:
        noted: dict[str, object] = (
            {'note': True} if note is True else {'noted_at': 'T', 'note': note}
        )
        return {'kind': 'sticker', 'sticker': address} | noted

    shown = [
        {'id': 1, 'media': media('cats/0', 'a cat')},
        {'id': 2, 'media': media('cats/1', 'a dog')},
        {'id': 3, 'media': media('cats/1', 'a dog')},
    ]
    monkeypatch.setattr(mtproto.Mtproto, 'describe', AsyncMock(return_value=shown))
    known = Known((), {}, {}, None, notes={'cats/0': {'noted_at': 'T', 'note': 'a cat'}})
    client = MagicMock(get_messages=AsyncMock(return_value=[]))
    result = await tools(client, agent, known)['read'].handler({'chat': 'over_bot'})
    assert json.loads(result['content'][0]['text']) == [
        {'id': 1, 'media': media('cats/0', True)},
        {'id': 2, 'media': media('cats/1', 'a dog')},
        {'id': 3, 'media': media('cats/1', True)},
    ]


def forum_topic(id: int, title: str, top: int) -> ForumTopic:
    return ForumTopic(
        id, None, PeerUser(9), title, 0, top, 0, 0, 0, 0, 0, 0, PeerUser(9), PeerNotifySettings()
    )


async def test_topics_lists_the_latest_active_topics_with_their_last_messages():
    agent = fresh()
    db.add_ai_grant(agent, 9, 0)
    topics = [
        forum_topic(5, 'Pla\u200bns', 12),
        ForumTopicDeleted(3),
        forum_topic(1, 'General', 11),
    ]
    client = AsyncMock(return_value=ForumTopics(3, topics, [], [], [], 0))
    client.get_messages = AsyncMock(return_value=[message(12, 'latest'), None])
    result = await tools(client, agent)['read'].handler(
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
    agent = fresh()
    db.add_ai_grant(agent, 9, 5)
    assert [db.has_ai_grant(agent, 9, t) for t in (5, 6, 0)] == [True, False, False]
    assert not db.has_ai_grant(fresh(), 9, 5)
    db.add_ai_grant(agent, 9, 0)
    assert [db.has_ai_grant(agent, 9, t) for t in (5, 6, 0)] == [True, True, True]


class Chat:
    '''A client that posts in topic 5 of a chat as message 10, and delivers
    the events of the chat to the handlers of a wait.'''

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, before: list[MagicMock] | None = None):
        monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
        monkeypatch.setattr(peers, 'QUIET_SECS', QUIET)
        monkeypatch.setattr(peers, 'ACTION_SECS', 10 * QUIET)
        self.handlers: list[tuple[Any, Any]] = []
        # The messages after the post, newest first.
        self.msgs = before or []
        self.client = MagicMock(
            send_message=AsyncMock(return_value=posted()),
            get_messages=AsyncMock(side_effect=lambda *_, **__: list(self.msgs)),
            add_event_handler=lambda *h: self.handlers.append(h),
            remove_event_handler=lambda *h: self.handlers.remove(h),
        )
        self.agent = fresh()
        db.add_ai_grant(self.agent, 9, 5)

    def post(self, wait: float) -> asyncio.Future[dict[str, Any]]:
        args = {'chat': 'over_bot', 'topic': 5, 'text': 'hi', 'wait': wait}
        return asyncio.ensure_future(tools(self.client, self.agent)['post'].handler(args))

    async def emit(self, kind: type, event: object):
        for callback, builder in list(self.handlers):
            if isinstance(builder, kind):
                await callback(event)

    async def reply(self, id: int, text: str, topic: int = 5):
        m = message(id, text)
        m.reply_to = MessageReplyHeader(reply_to_msg_id=topic, forum_topic=True)
        if topic == 5:
            self.msgs.insert(0, m)
        await self.emit(events.NewMessage, MagicMock(message=m))

    async def act(self, action: TypeSendMessageAction, topic: int = 5):
        update = UpdateChannelUserTyping(1, PeerUser(9), action, top_msg_id=topic)
        await self.emit(
            events.UserUpdate, MagicMock(action=action, sender_id=9, original_update=update)
        )


QUIET = 0.05


async def test_post_returns_the_replies_once_the_chat_is_quiet(monkeypatch: pytest.MonkeyPatch):
    chat = Chat(monkeypatch)
    call = chat.post(60)
    await until(lambda: chat.handlers)
    # A message in another topic is no reply.
    await chat.reply(11, 'elsewhere', topic=6)
    await asyncio.sleep(2 * QUIET)
    assert not call.done()
    await chat.reply(12, 'answer')
    await asyncio.sleep(QUIET / 2)
    await chat.reply(13, 'more')
    result = await asyncio.wait_for(call, 20 * QUIET)
    # Telethon would parse the text as Markdown.
    assert chat.client.send_message.call_args.kwargs == {'reply_to': 5, 'parse_mode': None}
    assert chat.client.get_messages.call_args.kwargs | {'limit': 0} == {
        'limit': 0,
        'min_id': 10,
        'reply_to': 5,
    }
    assert texts(result, 'replies') == ['answer', 'more']
    assert json.loads(result['content'][0]['text'])['sent'] == {
        'id': 10,
        'date': chat_tools.stamp(POSTED),
    }
    assert chat.handlers == []


async def test_post_waits_while_someone_types(monkeypatch: pytest.MonkeyPatch):
    chat = Chat(monkeypatch)
    call = chat.post(60)
    await until(lambda: chat.handlers)
    await chat.reply(11, 'answer')
    await chat.act(SendMessageTypingAction())
    # Typing in another topic leaves the wait as it is.
    await chat.act(SendMessageCancelAction(), topic=6)
    await asyncio.sleep(2 * QUIET)
    assert not call.done()
    # The message ends the typing of its sender.
    await chat.reply(12, 'more')
    assert texts(await asyncio.wait_for(call, 3 * QUIET), 'replies') == ['answer', 'more']


async def test_post_stops_waiting_once_the_typing_is_cancelled(monkeypatch: pytest.MonkeyPatch):
    chat = Chat(monkeypatch)
    call = chat.post(60)
    await until(lambda: chat.handlers)
    await chat.reply(11, 'answer')
    await chat.act(SendMessageTypingAction())
    await chat.act(SendMessageCancelAction())
    assert texts(await asyncio.wait_for(call, 3 * QUIET), 'replies') == ['answer']


async def test_post_returns_a_reply_that_arrived_before_it_listened(
    monkeypatch: pytest.MonkeyPatch,
):
    chat = Chat(monkeypatch, before=[message(11, 'answer')])
    result = await asyncio.wait_for(chat.post(60), 20 * QUIET)
    assert texts(result, 'replies') == ['answer']
    assert 'timed_out' not in json.loads(result['content'][0]['text'])


@pytest.mark.parametrize(('wait', 'limit'), [(QUIET, 60), (60, QUIET)])
async def test_post_stops_waiting_after_its_wait_or_the_limit(
    monkeypatch: pytest.MonkeyPatch, wait: float, limit: float
):
    chat = Chat(monkeypatch)
    monkeypatch.setattr(peers, 'WAIT_LIMIT', limit)
    call = chat.post(wait)
    await until(lambda: chat.handlers)
    await chat.act(SendMessageTypingAction())
    result = await asyncio.wait_for(call, 20 * QUIET)
    assert json.loads(result['content'][0]['text'])['timed_out']
    assert chat.handlers == []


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


async def test_read_searches_within_a_topic():
    agent = fresh()
    db.add_ai_grant(agent, 9, 5)
    header = MessageReplyHeader(forum_topic=True, reply_to_msg_id=5)
    found: list[TypeMessage] = [
        patched.Message(id, PeerUser(9), POSTED, text, reply_to=header)
        for id, text in ((4, 'later'), (3, 'earlier'))
    ]
    # The messages fill in their senders through the synchronous parts of the client.
    search = AsyncMock(return_value=Messages(found, [], [], [User(9, first_name='Over')]))
    client = MagicMock(side_effect=search)
    result = await tools(client, agent)['read'].handler(
        {'chat': 'over_bot', 'topic': 5, 'query': 'q', 'before_id': 8, 'limit': 2}
    )
    entries = json.loads(result['content'][0]['text'])
    assert [(e['text'], e['from']['name']) for e in entries] == [
        ('earlier', 'Over'),
        ('later', 'Over'),
    ]
    [request] = search.call_args.args
    assert isinstance(request, SearchRequest)
    assert (request.q, request.top_msg_id, request.offset_id, request.limit) == ('q', 5, 8, 2)


FORUM = User(9, first_name='Over', username='over_bot', bot_forum_view=True)


@pytest.mark.parametrize(
    ('entity', 'args', 'header', 'topic', 'reply_to'),
    [
        (FORUM, {}, None, 1, None),
        (FORUM, {'reply_to': 9}, MessageReplyHeader(forum_topic=True, reply_to_msg_id=5), 5, 9),
        (FORUM, {'reply_to': 9}, None, 1, 9),
        (FORUM, {'topic': 1}, None, 1, None),
        (FORUM, {'topic': 5}, None, 5, 5),
        (User(9, first_name='Over'), {}, None, 0, None),
    ],
)
async def test_a_post_asks_only_for_the_topic_that_it_goes_to(
    monkeypatch: pytest.MonkeyPatch,
    entity: User,
    args: dict[str, object],
    header: MessageReplyHeader | None,
    topic: int,
    reply_to: int | None,
):
    monkeypatch.setattr(chat_tools.bot.bot, 'id', 7)
    agent = fresh()
    db.add_ai_grant(agent, 9, topic)
    target = message(9, 'x')
    target.reply_to = header
    client = MagicMock(
        send_message=AsyncMock(return_value=posted()),
        get_messages=AsyncMock(return_value=target),
    )
    post = tools(client, agent)['post']
    client.get_entity.return_value = entity
    await post.handler({'chat': 'over_bot', 'text': 'hi'} | args)
    assert client.send_message.call_args.kwargs['reply_to'] == reply_to


async def test_the_grant_of_the_general_topic_says_so(owner: Owner):
    client = MagicMock()
    post = tools(client)['post']
    client.get_entity.return_value = FORUM
    call = asyncio.ensure_future(post.handler({'chat': 'over_bot', 'text': 'hi'}))
    await until(lambda: owner.requests)
    assert owner.requests[0].text == (
        'Inoue asks to read and post as you in Over (@over_bot), the General topic.'
    )
    call.cancel()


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
    agent = fresh()
    db.add_ai_grant(agent, 9, 5)
    target = message(9, 'x')
    target.reply_to = header
    client = MagicMock(
        send_message=AsyncMock(return_value=posted()),
        get_messages=AsyncMock(return_value=target),
    )
    post = tools(client, agent)['post'].handler(
        {'chat': 'over_bot', 'topic': 5, 'reply_to': 9, 'text': 'hi'}
    )
    if allowed:
        await post
        assert client.send_message.call_args.kwargs['reply_to'] == 9
    else:
        with pytest.raises(ValueError, match='outside topic 5'):
            await post
        client.send_message.assert_not_called()


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    '''The client that `/grants` looks up the chats 9 and 8, a forum, with, which
    knows no other chat. The other grants of the shared database are cleared.'''
    with db.conn:
        db.conn.execute('DELETE FROM AiGrant;')
    chats = {
        9: User(9, first_name='A&B', username='over_bot'),
        8: User(8, first_name='Forum', bot_forum_view=True),
    }

    async def input_entity(id: int) -> int:
        if id not in chats:
            raise ValueError(id)
        return id

    reader = object.__new__(mtproto.Mtproto)
    reader.client = client = MagicMock(
        get_input_entity=AsyncMock(side_effect=input_entity),
        get_entity=AsyncMock(side_effect=chats.__getitem__),
        get_dialogs=AsyncMock(),
    )
    monkeypatch.setattr(peers, 'mtproto', reader)
    return client


def chat(chat_id: int = USER_ID) -> FakeResponder:
    rs = FakeResponder('/grants')
    # `FakeResponder` wraps a `MagicMock` specced as a `Message`.
    cast('MagicMock', rs.get_message()).chat_id = chat_id
    return rs


async def test_grants_lists_each_grant_by_agent_with_a_button_to_revoke_it(
    lookups: MagicMock, caplog: pytest.LogCaptureFixture
):
    ids = [db.add_ai_grant(agent_at(3), 9, 0), db.add_ai_grant(agent_at(3), 8, 5)]
    ids += [db.add_ai_grant(agent_at(4), 8, 0), db.add_ai_grant(agent_at(4), 7, peers.GENERAL)]
    rs = chat()
    await peers.handle_grants(rs, rs.get_message())
    [(text, mode, markup)] = rs.replies
    assert mode == 'HTML'
    assert str(text).split('\n\n') == [
        (
            f'Agent <code>topic-3</code>\n<code>{ids[0]}</code> A&amp;B (@over_bot)\n'
            f'<code>{ids[1]}</code> Forum, topic 5'
        ),
        (
            f'Agent <code>topic-4</code>\n<code>{ids[2]}</code> Forum, all of its topics\n'
            f'<code>{ids[3]}</code> 7, the General topic'
        ),
    ]
    assert [[(b.text, b.callback_data) for b in row] for row in markup.inline_keyboard] == [
        [(f'Revoke {id}', f'grants_{id}')] for id in ids
    ]
    assert lookups.get_entity.await_count == 2
    assert [r.getMessage() for r in caplog.records] == ['ai: grants: no chat 7']


async def test_the_revoke_button_of_grants_revokes_its_grant_and_shows_the_rest(
    lookups: MagicMock,
):
    revoked, kept = db.add_ai_grant(agent_at(3), 9, 0), db.add_ai_grant(agent_at(3), 9, 5)
    rs = MagicMock()
    rs.as_edit_handle.return_value = handle = MagicMock(edit=AsyncMock())
    query = MagicMock(answer=AsyncMock())
    await peers.handle_revoke(rs, query, revoked)
    assert not db.has_ai_grant(agent_at(3), 9, 6)
    assert db.has_ai_grant(agent_at(3), 9, 5)
    [call] = handle.edit.await_args_list
    assert call.args[0] == (
        f'Agent <code>topic-3</code>\n<code>{kept}</code> A&amp;B (@over_bot), topic 5'
    )
    [[button]] = call.args[2].inline_keyboard
    assert button.callback_data == f'grants_{kept}'
    query.answer.assert_awaited_once_with()


async def test_grants_lists_the_grants_in_any_chat(lookups: MagicMock):
    db.add_ai_grant(agent_at(3), 9, 0)
    shown = []
    for rs in (chat(USER_ID), chat(0)):
        await peers.handle_grants(rs, rs.get_message())
        shown.append(rs.replies)
    assert shown[0] == shown[1]
    assert shown[0][0][0] != 'No grant.'
    with db.conn:
        db.conn.execute('DELETE FROM AiGrant;')
    rs = chat()
    await peers.handle_grants(rs, rs.get_message())
    assert rs.replies == [('No grant.', 'HTML', InlineKeyboardMarkup([]))]
