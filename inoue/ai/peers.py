'''The tools that read and post in other chats as `USER_ID` over MTProto, in the
chats and topics that `USER_ID` grants to a session, each with a button, and
`/grants`, which lists the grants of every session.'''

import asyncio
import html
import json

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

import telegram

from claude_agent_sdk import tool
from telegram import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode
from telethon.errors import RPCError
from telethon.events import MessageEdited, NewMessage, UserUpdate
from telethon.tl.functions.messages import GetForumTopicsRequest, SearchRequest
from telethon.tl.types import (
    Channel,
    ForumTopic,
    InputMessagesFilterEmpty,
    Message,
    SendMessageCancelAction,
    User,
)
from telethon.utils import get_display_name, get_peer_id

from bot import Responder, bot, callback_query, command
from inoue.db import db
from inoue.log import log
from inoue.text import tilde, visible

from .agents import agent_id, agent_name, place_of
from .chat_tools import HISTORY_LIMIT, AgentKey, Fields, Tool, ToolResult, stamp, unnoted
from .mtproto import CHUNK, mtproto, topic_of

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from datetime import datetime

    from telethon.hints import EntityLike
    from telethon.tl import patched
    from telethon.tl.types import Document
    from telethon.tl.types.messages import ChannelMessages, ForumTopics, Messages, MessagesSlice

    from .known import Known
    from .mtproto import Mtproto

# How long a tool call waits for `USER_ID` to press a button.
GRANT_SECS = 10 * 60
WAIT_LIMIT = 5 * 60
# How long a chat stays quiet after the replies to a post before `post` returns
# them, and how long an action such as typing lasts unless its sender renews it.
QUIET_SECS = 3
ACTION_SECS = 6
# The topic of the messages of a forum that belong to no other topic.
GENERAL = 1


class TargetArgs(TypedDict):
    chat: str
    topic: NotRequired[int]


class ReadArgs(TargetArgs):
    before_id: NotRequired[int]
    limit: NotRequired[int]
    query: NotRequired[str]
    topics: NotRequired[bool]


class PostArgs(TargetArgs):
    reply_to: NotRequired[int]
    text: NotRequired[str]
    path: NotRequired[str]
    sticker: NotRequired[str]
    wait: NotRequired[float]


# The answer that the calls of a tool wait for, by the topic of the session,
# the chat and the topic of the chat of the grant that they ask for.
_requests: dict[tuple[int, int, int], asyncio.Future[bool]] = {}


def _markup(*buttons: tuple[str, str]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup.from_row(
        [InlineKeyboardButton(text, callback_data=f'grant_{data}') for text, data in buttons]
    )


def _forum(entity: object) -> bool:
    match entity:
        case Channel(forum=True) | User(bot_forum_view=True):
            return True
        case _:
            return False


def _name(chat_id: int, entity: object | None, topic: int) -> str:
    '''The name of the topic of the chat that a grant covers, where topic 0 is
    the whole chat, and `entity` is the chat or None when it is unknown.'''
    if entity is None:
        name = str(chat_id)
    else:
        name = visible(get_display_name(entity))
        if username := getattr(entity, 'username', None):
            name += f' (@{username})'
    if topic == GENERAL:
        return f'{name}, the General topic'
    if topic:
        return f'{name}, topic {topic}'
    return f'{name}, all of its topics' if _forum(entity) else name


async def _entity(chat_id: int) -> object | None:
    if mtproto is None:
        return None
    try:
        return await mtproto.client.get_entity(await mtproto.entity(chat_id))
    except ValueError, RPCError:
        log.warning('ai: grants: no chat %d', chat_id, exc_info=True)
        return None


async def _grants() -> tuple[str, InlineKeyboardMarkup]:
    '''The text of `/grants` in HTML, with a button that revokes each grant.'''
    grants = db.ai_grants()
    ids = list({chat_id: None for _, _, chat_id, _ in grants})
    chats = dict(zip(ids, await asyncio.gather(*map(_entity, ids)), strict=True))
    blocks: dict[int, list[str]] = {}
    rows: list[list[InlineKeyboardButton]] = []
    for id, agent, chat_id, topic in grants:
        name = html.escape(_name(chat_id, chats[chat_id], topic))
        blocks.setdefault(agent, [f'Agent <code>{agent_id(AgentKey(agent))}</code>']).append(
            f'<code>{id}</code> {name}'
        )
        rows.append([InlineKeyboardButton(f'Revoke {id}', callback_data=f'grants_{id}')])
    text = '\n\n'.join('\n'.join(lines) for lines in blocks.values()) or 'No grant.'
    return text, InlineKeyboardMarkup(rows)


@command
async def handle_grants(rs: Responder, msg: telegram.Message):
    '''Agent: Lists the chat permissions'''
    text, markup = await _grants()
    await rs.reply_cached(text, ParseMode.HTML, markup)


@callback_query('grants')
async def handle_revoke(rs: Responder, query: CallbackQuery, id: int):
    db.delete_ai_grant(id)
    text, markup = await _grants()
    if (handle := rs.as_edit_handle()) is not None:
        await handle.edit(text, ParseMode.HTML, markup, allow_not_modified=True)
    await query.answer()


@callback_query('grant')
async def handle_grant(query: CallbackQuery, action: str, *ids: int):
    '''Answers the request for the grant that the button holds, which stays
    valid after the call that asked has ended.'''
    match action, ids:
        case 'allow' | 'deny', (agent, chat_id, topic):
            if allowed := action == 'allow':
                id = db.add_ai_grant(agent, chat_id, topic)
                log.info('ai: agent %d: granted %d/%d', agent, chat_id, topic)
                await query.edit_message_reply_markup(_markup(('Revoke', f'revoke_{id}')))
            else:
                await query.edit_message_reply_markup()
            if (answer := _requests.pop((agent, chat_id, topic), None)) is not None:
                answer.set_result(allowed)
        case 'revoke', (id,):
            db.delete_ai_grant(id)
            await query.edit_message_reply_markup()
        case _:
            raise ValueError(f'bad grant callback: {action}')
    await query.answer()


class Peers:
    '''The chats and topics that the agent of one session of the private chat
    of `USER_ID` reads and posts in.'''

    __slots__ = ('_mtproto', '_cwd', '_agent', '_known')

    def __init__(
        self, mtproto: Mtproto, cwd: str, agent: AgentKey, known: Callable[[], Awaitable[Known]]
    ):
        self._mtproto = mtproto
        self._cwd = cwd
        self._agent = agent
        self._known = known

    def _describe(
        self, msgs: Iterable[patched.Message], *, topics: bool = False
    ) -> Awaitable[list[Fields]]:
        return self._mtproto.describe(msgs, self._agent, topics=topics)

    async def _grant(self, peer: EntityLike, topic: int):
        '''Returns once `USER_ID` grants the topic of the chat `peer`, where topic 0
        is the whole chat.'''
        chat_id = get_peer_id(peer)
        if db.has_ai_grant(self._agent, chat_id, topic):
            return
        name = _name(chat_id, await self._mtproto.client.get_entity(peer), topic)
        text = f'{agent_name(self._agent)} asks to read and post as you in {name}.'
        key = (self._agent, chat_id, topic)
        ids = '_'.join(map(str, key))
        answer = _requests.setdefault(key, asyncio.get_running_loop().create_future())
        home, thread_id = place_of(self._agent)
        await bot.send_message(
            home,
            text,
            message_thread_id=thread_id or None,
            reply_markup=_markup(('Allow', f'allow_{ids}'), ('Deny', f'deny_{ids}')),
        )
        try:
            async with asyncio.timeout(GRANT_SECS):
                # The other calls that ask for the grant wait for the same answer.
                allowed = await asyncio.shield(answer)
        except TimeoutError:
            raise ValueError('The owner has not answered the request yet.') from None
        if not allowed:
            raise ValueError('The owner denied the request.')

    async def _replies(self, peer: EntityLike, topic: int, after: int, limit: float) -> Fields:
        '''The messages after `after`, once one has arrived and for `QUIET_SECS`
        none has arrived or changed and nobody has shown an action such as
        typing, or after `limit` seconds.'''
        client = self._mtproto.client
        loop = asyncio.get_running_loop()
        changed = asyncio.Event()
        # When the action that each sender shows ends, unless it cancels it or
        # sends a message first.
        acting: dict[int | None, float] = {}
        arrived = False

        async def fetch() -> list[patched.Message]:
            msgs = await client.get_messages(
                peer, limit=CHUNK, min_id=after, reply_to=topic or None
            )
            return cast('list[patched.Message]', msgs)

        async def on_message(event: NewMessage.Event | MessageEdited.Event):
            m = event.message
            if m.id > after and (not topic or (topic_of(m) or GENERAL) == topic):
                nonlocal arrived
                acting.pop(m.sender_id, None)
                arrived = True
                changed.set()

        async def on_action(event: UserUpdate.Event):
            u = event.original_update
            if (
                event.action is None
                or topic
                and (getattr(u, 'top_msg_id', None) or GENERAL) != topic
            ):
                return
            if isinstance(event.action, SendMessageCancelAction):
                acting.pop(event.sender_id, None)
            else:
                acting[event.sender_id] = loop.time() + ACTION_SECS
            changed.set()

        handlers = [
            (on_message, NewMessage(chats=peer)),
            (on_message, MessageEdited(chats=peer)),
            (on_action, UserUpdate(chats=peer)),
        ]
        for handler in handlers:
            client.add_event_handler(*handler)
        try:
            deadline = loop.time() + limit
            # A reply may have arrived before the handlers.
            arrived = arrived or bool(await fetch())
            while (left := deadline - loop.time()) > 0:
                changed.clear()
                if arrived:
                    left = min(left, max(QUIET_SECS, max(acting.values(), default=0) - loop.time()))
                try:
                    async with asyncio.timeout(left):
                        await changed.wait()
                except TimeoutError:
                    if arrived and loop.time() < deadline:
                        return {'replies': await self._describe(reversed(await fetch()))}
        finally:
            for handler in handlers:
                client.remove_event_handler(*handler)
        return {'replies': await self._describe(reversed(await fetch())), 'timed_out': True}

    async def _topics(self, peer: EntityLike, limit: int, query: str | None) -> list[Fields]:
        '''The latest active `limit` topics of the forum `peer` whose titles match
        `query`, each with its last message.'''
        client = self._mtproto.client
        input_peer = await client.get_input_entity(peer)
        r = cast(
            'ForumTopics',
            await client(GetForumTopicsRequest(input_peer, None, 0, 0, limit, q=query)),
        )
        topics = [t for t in r.topics if isinstance(t, ForumTopic)]
        last = cast(
            'list[patched.Message | None]',
            await client.get_messages(peer, ids=[t.top_message for t in topics]),
        )
        return [
            {
                'id': t.id,
                'title': visible(t.title),
                'last': None if m is None else (await self._describe([m]))[0],
            }
            for t, m in zip(topics, last, strict=True)
        ]

    async def _search(
        self, peer: EntityLike, query: str, topic: int, limit: int, before_id: int
    ) -> list[patched.Message]:
        '''The messages of `topic` before `before_id` that Telegram's search matches
        with `query`, newest first, which `get_messages` searches only outside a
        topic.'''
        client = self._mtproto.client
        input_peer = await client.get_input_entity(peer)
        r = cast(
            'Messages | MessagesSlice | ChannelMessages',
            await client(
                SearchRequest(
                    input_peer,
                    query,
                    InputMessagesFilterEmpty(),
                    None,
                    None,
                    before_id,
                    0,
                    limit,
                    0,
                    0,
                    0,
                    top_msg_id=topic,
                )
            ),
        )
        entities = {get_peer_id(e): e for e in (*r.users, *r.chats)}
        msgs = cast('list[patched.Message]', [m for m in r.messages if isinstance(m, Message)])
        for m in msgs:
            # As `get_messages` does, which leaves the sender and the chat of a
            # message of a raw request unset.
            m._finish_init(client, entities, input_peer)
        return msgs

    async def _message(self, peer: EntityLike, message_id: int) -> patched.Message:
        m = await self._mtproto.client.get_messages(peer, ids=message_id)
        if m is None:
            raise ValueError(f'No message {message_id}.')
        return cast('patched.Message', m)

    def tools(self) -> list[Tool]:
        client = self._mtproto.client

        @tool(
            'read',
            'Read messages of another chat as the owner, by its `chat`, a username or an id, '
            'and optionally of one forum `topic`, ending before '
            "`before_id`. With `query`, read only the messages that Telegram's search "
            'matches with it. With `topics`, list the topics of the forum instead, and with '
            '`query` only those whose titles match it. The owner grants you a chat once per '
            'session, which the call waits for, and a call with `topic` needs '
            'the grant of that topic only.',
            ReadArgs,
        )
        async def read(args: ReadArgs) -> ToolResult:
            if args.get('topics') and ('topic' in args or 'before_id' in args):
                raise ValueError('`topics` takes no `topic` or `before_id`.')
            peer = await self._mtproto.peer(args['chat'])
            topic = args.get('topic')
            await self._grant(peer, topic or 0)
            topics = args.get('topics', False)
            limit = min(args.get('limit', 20 if topics else 50), HISTORY_LIMIT)
            query = args.get('query')
            before_id = args.get('before_id', 0)
            if topics:
                entries = await self._topics(peer, limit, query)
            else:
                msgs = await (
                    self._search(peer, query, topic, limit, before_id)
                    if query is not None and topic is not None
                    else client.get_messages(
                        peer, limit=limit, offset_id=before_id, search=query, reply_to=topic
                    )
                )
                entries = await self._describe(
                    reversed(cast('list[patched.Message]', msgs)), topics=topic is None
                )
            entries = await unnoted(entries, self._known)
            return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}

        @tool(
            'post',
            'Post in another chat as the owner, by its `chat`, a username or an id, '
            'and optionally in one forum `topic` and in reply to `reply_to`: a `text`, a file on '
            'the host by its `path`, with the `text` as its caption, or a sticker that the '
            'stickers tool shows, as `<pack>/<number>`. With `wait`, also return the messages '
            'that arrive after it, once one has arrived and the chat or the topic has been '
            f'quiet for {QUIET_SECS} seconds with nobody typing, or after `wait` seconds, at '
            f'most {WAIT_LIMIT}. The owner grants you a chat once per session, which the call '
            'waits for, and a post in a forum needs the grant of its topic only.',
            PostArgs,
        )
        async def post(args: PostArgs) -> ToolResult:
            content = {k: v for k, v in args.items() if k in ('path', 'sticker', 'text')}
            file: str | Document | None
            match content:
                case {'path': str(name), **rest} if rest.keys() <= {'text'}:
                    path = Path(self._cwd, Path(name).expanduser())
                    if not path.is_file():
                        raise ValueError(f'No file at {tilde(path)}.')
                    file = str(path)
                case {'sticker': str(address)} if len(content) == 1:
                    file = await self._mtproto.document(address)
                case {'text': str(text)} if text and len(content) == 1:
                    file = None
                case _:
                    raise ValueError(
                        'Give a `text`, a `path` with an optional `text`, or a `sticker`.'
                    )
            peer = await self._mtproto.peer(args['chat'])
            reply_to = args.get('reply_to')
            # The topic of the replied message, which a reply in another topic
            # would leave.
            replied = (
                None
                if reply_to is None
                else topic_of(await self._message(peer, reply_to)) or GENERAL
            )
            topic = args.get('topic')
            if topic is None:
                topic = (replied or GENERAL) if _forum(await client.get_entity(peer)) else 0
            elif replied not in (None, topic):
                raise ValueError(f'Message {reply_to} lies outside topic {topic}.')
            await self._grant(peer, topic)
            # A post in the General topic replies to no topic message. Telethon
            # takes None for no reply, which its annotations leave out.
            to = cast('int', reply_to or (topic if topic > GENERAL else None))
            text = args.get('text', '')
            sent = await (
                client.send_message(peer, text, reply_to=to, parse_mode=None)
                if file is None
                else client.send_file(peer, file, caption=text, reply_to=to, parse_mode=None)
            )
            sent = cast('patched.Message', sent)
            log.info('ai: agent %d: posted %d in %s', self._agent, sent.id, args['chat'])
            # The call holds the content of the message.
            fields: Fields = {'sent': {'id': sent.id, 'date': stamp(cast('datetime', sent.date))}}
            if (wait := args.get('wait')) is not None:
                fields |= await self._replies(peer, topic, sent.id, min(wait, WAIT_LIMIT))
                fields = await unnoted(fields, self._known)
            return {'content': [{'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}]}

        return [read, post]
