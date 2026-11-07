'''The tools that read and post in other chats as `USER_ID` over MTProto, in the
chats and topics that `USER_ID` grants to a session, each with a button.'''

import asyncio
import itertools
import json

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from claude_agent_sdk import tool
from telegram import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from telethon.tl.functions.messages import GetForumTopicsRequest
from telethon.tl.types import ForumTopic, User
from telethon.utils import get_display_name, get_peer_id

from bot import bot, callback_query
from inoue.db import db
from inoue.env import USER_ID
from inoue.log import log
from inoue.text import tilde, visible

from .chat_tools import HISTORY_LIMIT, Fields, Tool, ToolResult, stamp
from .mtproto import CHUNK, topic_of

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from telethon.hints import EntityLike
    from telethon.tl import patched
    from telethon.tl.types import Document

    from .mtproto import Mtproto

# How long a tool call waits for `USER_ID` to press a button.
GRANT_SECS = 10 * 60
POLL_SECS = 2
WAIT_LIMIT = 5 * 60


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


# The answer to each request that waits for a button, by the number in its
# callback data.
_requests: dict[int, asyncio.Future[bool]] = {}
_numbers = itertools.count()


def _markup(*buttons: tuple[str, str]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup.from_row(
        [InlineKeyboardButton(text, callback_data=f'grant_{data}') for text, data in buttons]
    )


@callback_query('grant')
async def handle_grant(query: CallbackQuery, action: str, n: int):
    match action:
        case 'allow' | 'deny':
            if (answer := _requests.pop(n, None)) is None:
                return await query.answer('The request has expired.')
            answer.set_result(action == 'allow')
        case 'revoke':
            db.delete_ai_grant(n)
            if isinstance(m := query.message, Message) and m.text is not None:
                await m.edit_text(f'{m.text.rpartition("\n\n")[0]}\n\nRevoked.')
        case _:
            raise ValueError(f'bad grant callback: {action}')
    await query.answer()


class Peers:
    '''The chats and topics that one session of the private chat of `USER_ID`
    reads and posts in.'''

    __slots__ = ('_mtproto', '_cwd', '_session_id', '_thread_id')

    def __init__(self, mtproto: Mtproto, cwd: str, session_id: str, thread_id: int):
        self._mtproto = mtproto
        self._cwd = cwd
        self._session_id = session_id
        self._thread_id = thread_id

    async def _target(self, args: TargetArgs) -> EntityLike:
        '''The peer of the chat in `args`, once `USER_ID` grants its topic.'''
        peer = await self._mtproto.peer(args['chat'])
        chat_id = get_peer_id(peer)
        topic = args.get('topic', 0)
        if db.has_ai_grant(self._session_id, chat_id, topic):
            return peer
        entity = await self._mtproto.client.get_entity(peer)
        name = visible(get_display_name(entity))
        if username := getattr(entity, 'username', None):
            name += f' (@{username})'
        if topic:
            name += f', topic {topic}'
        elif getattr(entity, 'forum', False) or (
            isinstance(entity, User) and entity.bot_forum_view
        ):
            name += ', all of its topics'
        text = f'{bot.bot.first_name} asks to read and post as you in {name}.'
        n = next(_numbers)
        _requests[n] = answer = asyncio.get_running_loop().create_future()
        m = await bot.send_message(
            USER_ID,
            text,
            message_thread_id=self._thread_id or None,
            reply_markup=_markup(('Allow', f'allow_{n}'), ('Deny', f'deny_{n}')),
        )
        try:
            async with asyncio.timeout(GRANT_SECS):
                allowed = await answer
        except TimeoutError:
            await m.edit_text(f'{text}\n\nExpired.')
            raise ValueError('Your owner did not answer the request in time.') from None
        finally:
            _requests.pop(n, None)
        if not allowed:
            await m.edit_text(f'{text}\n\nDenied.')
            raise ValueError('Your owner denied the request.')
        id = db.add_ai_grant(self._session_id, chat_id, topic)
        log.info('ai: %s: granted %d/%d', self._session_id, chat_id, topic)
        await m.edit_text(f'{text}\n\nAllowed.', reply_markup=_markup(('Revoke', f'revoke_{id}')))
        return peer

    async def _replies(self, peer: EntityLike, topic: int, after: int, quiet: float) -> Fields:
        '''The messages after `after`, once one has arrived and none has arrived,
        changed or gone for `quiet` seconds, or after `WAIT_LIMIT` seconds.'''
        client = self._mtproto.client
        loop = asyncio.get_running_loop()
        msgs: list[patched.Message] = []
        state: Sequence[tuple[object, ...]] = ()
        changed = start = loop.time()
        while loop.time() - start < WAIT_LIMIT:
            await asyncio.sleep(POLL_SECS)
            msgs = cast(
                'list[patched.Message]',
                await client.get_messages(peer, limit=CHUNK, min_id=after, reply_to=topic or None),
            )
            if (new := [(m.id, m.edit_date, m.message) for m in msgs]) != state:
                state = new
                changed = loop.time()
            elif state and loop.time() - changed >= quiet:
                return {'replies': await self._mtproto.describe(reversed(msgs))}
        return {'replies': await self._mtproto.describe(reversed(msgs)), 'timed_out': True}

    async def _topics(self, peer: EntityLike, limit: int, query: str | None) -> list[Fields]:
        '''The latest active `limit` topics of the forum `peer` whose titles match
        `query`, each with its last message.'''
        client = self._mtproto.client
        input_peer = await client.get_input_entity(peer)
        r = await client(GetForumTopicsRequest(input_peer, None, 0, 0, limit, q=query))
        topics = [t for t in r.topics if isinstance(t, ForumTopic)]
        last = cast(
            'list[patched.Message | None]',
            await client.get_messages(peer, ids=[t.top_message for t in topics]),
        )
        return [
            {
                'id': t.id,
                'title': visible(t.title),
                'last': None if m is None else (await self._mtproto.describe([m]))[0],
            }
            for t, m in zip(topics, last, strict=True)
        ]

    async def _check_topic(self, peer: EntityLike, message_id: int, topic: int):
        '''Checks that a message lies in `topic`, which a reply in another topic
        would leave.'''
        m = await self._mtproto.client.get_messages(peer, ids=message_id)
        match cast('patched.Message | None', m):
            case None:
                raise ValueError(f'No message {message_id}.')
            case m if topic_of(m) != topic:
                raise ValueError(f'Message {message_id} lies outside topic {topic}.')

    def tools(self) -> list[Tool]:
        client = self._mtproto.client

        @tool(
            'read',
            'Read messages of another chat as your owner, by its `chat`, a username or a '
            'Bot API id, and optionally of one forum `topic`, oldest first, ending before '
            "`before_id`. With `query`, read only the messages that Telegram's search "
            'matches with it, outside a topic. With `topics`, list the topics of the forum '
            'instead, and with `query` only those whose titles match it. Your owner grants '
            'each chat or topic once per session with a button, which the call waits for.',
            ReadArgs,
        )
        async def read(args: ReadArgs) -> ToolResult:
            if 'topic' in args and ('query' in args or args.get('topics')):
                raise ValueError('`query` and `topics` work only outside a topic.')
            if args.get('topics') and 'before_id' in args:
                raise ValueError('`topics` takes no `before_id`.')
            peer = await self._target(args)
            topics = args.get('topics', False)
            limit = min(args.get('limit', 20 if topics else 50), HISTORY_LIMIT)
            if topics:
                entries = await self._topics(peer, limit, args.get('query'))
            else:
                msgs = await client.get_messages(
                    peer,
                    limit=limit,
                    offset_id=args.get('before_id', 0),
                    search=args.get('query'),
                    reply_to=args.get('topic'),
                )
                entries = await self._mtproto.describe(
                    reversed(cast('list[patched.Message]', msgs)), topics='topic' not in args
                )
            return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}

        @tool(
            'post',
            'Post in another chat as your owner, by its `chat`, a username or a Bot API id, '
            'and optionally in one forum `topic` and in reply to `reply_to`: a `text`, a file on '
            'the host by its `path`, absolute or relative to your working directory, with '
            'the `text` as its caption, or a sticker that the stickers tool shows, as '
            '`<pack>/<number>`. With `wait`, also return the messages that arrive after it, '
            'once one has arrived and the chat or the topic has been quiet for `wait` seconds, '
            f'or after {WAIT_LIMIT} seconds. Your owner grants each chat or topic once per '
            'session with a button, which the call waits for.',
            PostArgs,
        )
        async def post(args: PostArgs) -> ToolResult:
            topic = args.get('topic', 0)
            # Telethon takes None for no reply, which its annotations leave out.
            reply_to = cast('int', args.get('reply_to') or topic or None)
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
            peer = await self._target(args)
            if topic and reply_to != topic:
                await self._check_topic(peer, reply_to, topic)
            text = args.get('text', '')
            sent = await (
                client.send_message(peer, text, reply_to=reply_to, parse_mode=None)
                if file is None
                else client.send_file(peer, file, caption=text, reply_to=reply_to, parse_mode=None)
            )
            sent = cast('patched.Message', sent)
            log.info('ai: %s: posted %d in %s', self._session_id, sent.id, args['chat'])
            # The call holds the content of the message.
            fields: Fields = {'sent': {'id': sent.id, 'date': stamp(cast('datetime', sent.date))}}
            if (quiet := args.get('wait')) is not None:
                fields |= await self._replies(peer, topic, sent.id, quiet)
            return {'content': [{'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}]}

        return [read, post]
