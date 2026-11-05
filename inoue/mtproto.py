import base64
import json
import os

from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast

from claude_agent_sdk import create_sdk_mcp_server, tool
from telethon import TelegramClient
from telethon.tl.functions.channels import GetFullChannelRequest
from telethon.tl.functions.users import GetFullUserRequest
from telethon.tl.types import Channel, PeerUser, User
from telethon.utils import (
    get_display_name,
    get_input_channel,
    get_input_user,
    get_peer,
    get_peer_id,
)

from bot import bot

from .env import USER_ID
from .text import visible

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from datetime import datetime

    from claude_agent_sdk import McpSdkServerConfig
    from telethon.hints import EntityLike
    from telethon.tl.custom.file import File
    from telethon.tl.patched import Message
    from telethon.tl.types import TypeInputChannel

    from .known import Known

HISTORY_LIMIT = 200
# Telegram returns at most this many messages per request.
CHUNK = 100
SCAN_CHUNKS = 10
MISSED_LIMIT = 20
# The Claude API rejects larger images.
IMAGE_LIMIT = 5 << 20
TEXT_LIMIT = 100_000
SAVE_DIR = 'media'

SERVER = 'telegram'
TOOLS = tuple(f'mcp__{SERVER}__{name}' for name in ('chat', 'media', 'profile'))

type ToolResult = dict[str, Any]
type Fields = dict[str, object]


class ChatArgs(TypedDict):
    before_id: NotRequired[int]
    limit: NotRequired[int]
    query: NotRequired[str]
    from_message_id: NotRequired[int]


class MessageArgs(TypedDict):
    message_id: int


class MediaArgs(MessageArgs):
    save: NotRequired[bool]


def _error(text: str) -> ToolResult:
    return {'content': [{'type': 'text', 'text': text}], 'is_error': True}


def _image(data: bytes, mime: str) -> ToolResult:
    return {
        'content': [{'type': 'image', 'data': base64.b64encode(data).decode(), 'mimeType': mime}]
    }


async def _download(m: Message) -> bytes:
    if (data := await m.download_media(file=bytes)) is None:
        raise RuntimeError(f'Telethon downloaded nothing from message {m.id}')
    return data


def stamp(t: datetime) -> str:
    # The local zone is the owner's, and the CLI states today's date in it too.
    return f'{t.astimezone():%Y-%m-%d %H:%M %z}'


def named(name: str | None, username: str | None, id: int | None) -> Fields:
    fields: Fields = {'name': visible(name or '?')}
    if username:
        fields['username'] = username
    if id == bot.bot.id:
        fields['role'] = 'bot'
    elif id == USER_ID:
        fields['role'] = 'owner'
    return fields


def media(kind: str, mime: str | None, name: str | None) -> Fields:
    '''The `media` of a message in a prompt or in the history.'''
    fields: Fields = {'kind': kind}
    if mime:
        fields['mime'] = mime
    if name:
        fields['name'] = name
    return fields


def _kind(m: Message) -> str:
    for kind, f in (
        ('photo', m.photo),
        ('animation', m.gif),
        ('sticker', m.sticker),
        ('video_note', m.video_note),
        ('voice', m.voice),
        ('video', m.video),
        ('audio', m.audio),
    ):
        if f is not None:
            return kind
    return 'document'


def _mime(m: Message, f: File) -> str | None:
    return 'image/jpeg' if m.photo else f.mime_type


def _describe(m: Message) -> Fields:
    sender = m.sender
    username = sender.username if isinstance(sender, User | Channel) else None
    fields: Fields = {
        'id': m.id,
        'from': named(get_display_name(sender), username, m.sender_id),
    }
    if m.date is not None:
        fields['date'] = stamp(m.date)
    if m.reply_to_msg_id is not None:
        fields['reply_to'] = m.reply_to_msg_id
    if (f := m.file) is not None:
        fields['media'] = media(_kind(m), _mime(m, f), f.name)
    if m.message:
        fields['text'] = visible(m.message)
    return fields


async def _show(m: Message, f: File) -> ToolResult:
    mime = _mime(m, f) or ''
    if mime.startswith('image/'):
        if (f.size or 0) > IMAGE_LIMIT:
            return _error(f'The image has {f.size} bytes, over the limit of {IMAGE_LIMIT}.')
        return _image(await _download(m), mime)
    if mime.startswith('text/') or mime == 'application/json':
        if (f.size or 0) > TEXT_LIMIT:
            return _error(f'The file has {f.size} bytes, over the limit of {TEXT_LIMIT}.')
        text = (await _download(m)).decode(errors='replace')
        return {'content': [{'type': 'text', 'text': text}]}
    # Telegram keeps a thumbnail of a video, an animation, a sticker and many
    # other files, as a JPEG or a WebP.
    if (thumb := await m.download_media(file=bytes, thumb=-1)) is None:
        return _error(f'Unsupported media type: {mime or "unknown"}.')
    # A WebP file holds `WEBP` at bytes 8 to 12 of its RIFF header.
    thumb_mime = 'image/webp' if thumb[8:12] == b'WEBP' else 'image/jpeg'
    return {
        'content': [
            {'type': 'text', 'text': f'The thumbnail of this {_kind(m)}.'},
            *_image(thumb, thumb_mime)['content'],
        ]
    }


class Mtproto:
    '''Reads chats as `USER_ID` over MTProto, which sees every message of a chat
    where the Bot API shows a guest message and the message it replies to.'''

    __slots__ = ('client',)

    def __init__(self, session: str, api_id: int, api_hash: str):
        self.client = TelegramClient(session, api_id, api_hash)

    async def start(self):
        await self.client.connect()
        if not await self.client.is_user_authorized():
            raise RuntimeError('Telethon session is not authorized')

    async def stop(self):
        # `disconnect` returns a future when the loop is running, and its
        # signature leaves the return type out.
        await cast('Awaitable[None]', self.client.disconnect())

    async def _entity(self, chat_id: int) -> EntityLike:
        try:
            return await self.client.get_input_entity(chat_id)
        except ValueError:
            # Telethon resolves a bare id only from its cache of access hashes,
            # which fetching the dialogs fills.
            await self.client.get_dialogs()
            return await self.client.get_input_entity(chat_id)

    async def missed(self, chat_id: int, after: int, before: int) -> tuple[list[Fields], bool]:
        '''The latest `MISSED_LIMIT` messages between the two ids, oldest first,
        and whether earlier ones were left out.'''
        msgs = [
            m
            async for m in self.client.iter_messages(
                await self._entity(chat_id), limit=MISSED_LIMIT + 1, min_id=after, max_id=before
            )
        ]
        return [_describe(m) for m in reversed(msgs[:MISSED_LIMIT])], len(msgs) > MISSED_LIMIT

    async def _message(self, chat_id: int, message_id: int) -> Message:
        # The signature names the raw `types.Message`, which Telethon replaces
        # with `patched.Message` on import.
        m = cast(
            'Message | None',
            await self.client.get_messages(await self._entity(chat_id), ids=message_id),
        )
        if m is None:
            raise ValueError(f'No message {message_id} in this chat.')
        return m

    async def _sender(self, chat_id: int, message_id: int) -> EntityLike:
        if (peer := await (await self._message(chat_id, message_id)).get_input_sender()) is None:
            raise ValueError(f'Message {message_id} has no sender.')
        return peer

    async def _profile(self, sender: EntityLike) -> Fields:
        fields: Fields = {}
        if not isinstance(get_peer(sender), PeerUser):
            # pyright infers `None` from the end of the unannotated helper, which raises there.
            channel = cast('TypeInputChannel', get_input_channel(sender))
            r = await self.client(GetFullChannelRequest(channel))
            if about := r.full_chat.about:
                fields['bio'] = visible(about)
            return fields
        r = await self.client(GetFullUserRequest(get_input_user(sender)))
        full = r.full_user
        if full.about:
            fields['bio'] = visible(full.about)
        if (b := full.birthday) is not None:
            fields['birthday'] = (
                f'{b.year}-{b.month:02}-{b.day:02}' if b.year else f'{b.month:02}-{b.day:02}'
            )
        if (cid := full.personal_channel_id) is not None:
            c = next(c for c in r.chats if isinstance(c, Channel) and c.id == cid)
            fields['personal_channel'] = named(c.title, c.username, None)
        return fields

    def server(
        self, chat_id: int, cwd: str, known: Callable[[], Awaitable[Known]]
    ) -> McpSdkServerConfig:
        client = self.client
        save_dir = Path(cwd, SAVE_DIR)

        @tool(
            'chat',
            'Read messages of the current chat, oldest first, ending before `before_id` '
            'or at the latest message. With `query`, read only the messages that '
            "Telegram's search matches with it, and with `from_message_id`, only those "
            'of the sender of that message.',
            ChatArgs,
        )
        async def chat(args: ChatArgs) -> ToolResult:
            entity = await self._entity(chat_id)
            limit = min(args.get('limit', 50), HISTORY_LIMIT)
            sender = from_user = None
            if (id := args.get('from_message_id')) is not None:
                peer = await self._sender(chat_id, id)
                sender = get_peer_id(peer)
                # In a private chat, Telethon leaves `from_user` out of the request,
                # filters each chunk locally and stops at a chunk without a match.
                if not isinstance(get_peer(entity), PeerUser):
                    from_user = peer
            msgs: list[Message] = []
            offset = args.get('before_id', 0)
            cut = False
            for _ in range(SCAN_CHUNKS):
                chunk = cast(
                    'list[Message]',
                    await client.get_messages(
                        entity,
                        limit=CHUNK,
                        offset_id=offset,
                        search=args.get('query'),
                        from_user=from_user,
                    ),
                )
                msgs += (m for m in chunk if sender is None or m.sender_id == sender)
                if len(msgs) >= limit or len(chunk) < CHUNK:
                    break
                offset = chunk[-1].id
            else:
                cut = True
            k = await known()
            text = json.dumps(
                [k.fold(_describe(m)) for m in reversed(msgs[:limit])], ensure_ascii=False
            )
            content = [{'type': 'text', 'text': text}]
            if cut:
                content.append(
                    {
                        'type': 'text',
                        'text': f'Stopped at message {offset} after scanning '
                        f'{SCAN_CHUNKS * CHUNK} messages, where `before_id` continues.',
                    }
                )
            return {'content': content}

        @tool(
            'media',
            'Download an image or a text file of a message, or the thumbnail of another '
            'file. With `save`, also save the file on the host and return its path.',
            MediaArgs,
        )
        async def media(args: MediaArgs) -> ToolResult:
            m = await self._message(chat_id, args['message_id'])
            if (f := m.file) is None:
                return _error('The message has no media.')
            shown = await _show(m, f)
            if not args.get('save'):
                return shown
            save_dir.mkdir(exist_ok=True)
            path = await m.download_media(file=str(save_dir / f'{chat_id}_{m.id}{f.ext}'))
            return {'content': [{'type': 'text', 'text': f'Saved at {path}.'}, *shown['content']]}

        @tool(
            'profile',
            'Show the profile of the sender of a message, with their profile photo.',
            MessageArgs,
        )
        async def profile(args: MessageArgs) -> ToolResult:
            sender = await self._sender(chat_id, args['message_id'])
            fields = await self._profile(sender)
            content: list[Fields] = [
                {'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}
            ]
            # Telethon documents `bytes` as a `file` that returns the photo itself,
            # which its annotations leave out.
            data = cast('bytes | None', await client.download_profile_photo(sender, bytes))  # pyright: ignore[reportArgumentType]
            # Telegram keeps profile photos at 640 pixels or less, far below `IMAGE_LIMIT`.
            if data is not None:
                content += _image(data, 'image/jpeg')['content']
            return {'content': content}

        return create_sdk_mcp_server(SERVER, tools=[chat, media, profile])


mtproto = (
    Mtproto(session, int(os.environ['TELETHON_API_ID']), os.environ['TELETHON_API_HASH'])
    if (session := os.environ.get('TELETHON_SESSION'))
    else None
)
