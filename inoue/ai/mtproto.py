import asyncio
import json
import os

from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import tool
from telegram import Dice
from telethon import TelegramClient
from telethon.tl.custom.file import File
from telethon.tl.functions.channels import GetFullChannelRequest
from telethon.tl.functions.messages import GetStickerSetRequest, GetWebPagePreviewRequest
from telethon.tl.functions.users import GetFullUserRequest
from telethon.tl.types import (
    Channel,
    Document,
    InputStickerSetID,
    InputStickerSetShortName,
    MessageActionTopicCreate,
    MessageMediaWebPage,
    MessageReplyHeader,
    PeerUser,
    Photo,
    User,
    WebPage,
    WebPagePending,
)
from telethon.utils import (
    get_display_name,
    get_input_channel,
    get_input_user,
    get_peer,
    get_peer_id,
)

from bot import StickerPayload, bot
from inoue.db import db
from inoue.text import visible

from . import packs
from .chat_tools import (
    HISTORY_LIMIT,
    MEDIA_DESCRIPTION,
    MISSED_LIMIT,
    SAVE_DIR,
    AgentKey,
    ChatArgs,
    Fields,
    MediaArgs,
    MessageArgs,
    Person,
    Tool,
    ToolResult,
    alone,
    error,
    full,
    image,
    listing,
    media,
    named,
    raw,
    saved,
    show,
    stamp,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping
    from datetime import datetime

    from claude_agent_sdk import SdkMcpTool
    from telegram import Sticker
    from telegram import StickerSet as BotStickerSet
    from telethon.hints import EntityLike
    from telethon.tl.custom.forward import Forward
    from telethon.tl.patched import Message
    from telethon.tl.types import TypeInputChannel
    from telethon.tl.types.messages import StickerSet, WebPagePreview

    from .known import Known

# Telegram returns at most this many messages per request.
CHUNK = 100
SCAN_CHUNKS = 10
# Telegram may still be fetching a page, and returns a pending preview meanwhile.
PREVIEW_TRIES = 6
PREVIEW_WAIT = 0.5
# How far the clock of this machine may differ from that of Telegram.
CLOCK_SECS = 1


async def _download(m: Message) -> bytes:
    if (data := await m.download_media(file=bytes)) is None:
        raise RuntimeError(f'Telethon downloaded nothing from message {m.id}')
    return data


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


def _sticker_set(m: Message) -> InputStickerSetID | None:
    '''The pack of the sticker in `m`.'''
    if m.sticker is None or (f := m.file) is None:
        return None
    return s if isinstance(s := f.sticker_set, InputStickerSetID) else None


def _page_file(w: WebPage) -> Photo | Document | None:
    return doc if isinstance(doc := w.photo or w.document, Photo | Document) else None


def _page_kind(doc: Photo | Document) -> tuple[str, str | None]:
    '''The kind and the MIME type of the file of a link preview.'''
    return ('photo', 'image/jpeg') if isinstance(doc, Photo) else ('document', doc.mime_type)


def page(w: WebPage) -> Fields:
    '''The fields of the link preview `w`.'''
    fields: Fields = {'url': w.url}
    for k, v in (
        ('site_name', w.site_name),
        ('title', w.title),
        ('description', w.description),
        ('author', w.author),
    ):
        if v:
            fields[k] = visible(v)
    if (doc := _page_file(w)) is not None:
        f = File(doc)
        fields['media'] = media(
            *_page_kind(doc), f.name, emoji=None, sticker=None, seconds=f.duration
        )
    return fields


def topic_of(m: Message) -> int | None:
    '''The forum topic of `m`, whose id is that of the message that created it.'''
    if isinstance(m.action, MessageActionTopicCreate):
        return m.id
    match m.reply_to:
        case MessageReplyHeader(forum_topic=True, reply_to_top_id=top, reply_to_msg_id=id):
            return top or id
        case _:
            return None


def _person(entity: object, id: int | None) -> Person:
    username = entity.username if isinstance(entity, User | Channel) else None
    return get_display_name(entity), username, id


def _origin(f: Forward) -> Person:
    if (id := f.sender_id or f.chat_id) is None:
        return f.original_fwd.from_name, None, None
    return _person(f.sender or f.chat, id)


def _describe(m: Message, place: Fields | None, *, topics: bool = False) -> Fields:
    '''`m`, whose sticker lies at `place` in its pack, with its forum topic when
    `topics` holds.'''
    sender = _person(m.sender, m.sender_id)
    fields: Fields = {'id': m.id, 'from': named(*sender)}
    key = 'text'
    if (forward := m.forward) is not None and (origin := _origin(forward)) != sender:
        fields['forwarded_from'] = named(*origin)
        key = 'forwarded_text'
    if m.date is not None:
        fields['date'] = stamp(m.date)
    if topics and (t := topic_of(m)) is not None:
        fields['topic'] = t
    # In a forum topic, a message that replies to nothing replies to the topic's
    # first message, and a reply to another message sets `reply_to_top_id`.
    match m.reply_to:
        case MessageReplyHeader(
            reply_to_msg_id=int(id), forum_topic=topic, reply_to_top_id=top
        ) if not topic or top is not None:
            fields['reply_to'] = id
    match m.reply_to:
        case MessageReplyHeader(quote_text=str(quote)):
            fields['quote'] = visible(quote)
    # Telethon gives the photo or the document of a link preview as the message's.
    preview = None
    if isinstance(m.media, MessageMediaWebPage):
        if isinstance(w := m.media.webpage, WebPage):
            preview = page(w)
    elif (f := m.file) is not None:
        emoji, seconds = (f.emoji, None) if m.sticker else (None, f.duration)
        fields['media'] = media(
            _kind(m), _mime(m, f), f.name, emoji=emoji, sticker=place, seconds=seconds
        )
    elif m.media is not None:
        fields['content'] = raw(m.media.to_dict())
    if m.action is not None:
        fields['action'] = raw(m.action.to_dict())
    if m.rich_message is not None:
        fields['rich'] = raw(m.rich_message.to_dict())
    if m.message:
        fields[key] = visible(m.message)
    if preview is not None:
        fields['preview'] = preview
    return fields


def _place(
    m: Message,
    sets: Mapping[int, StickerSet],
    found: Mapping[str, BotStickerSet | None],
    reader: AgentKey | None,
) -> Fields | None:
    '''The place of the sticker in `m` in its pack, which `sets` holds by its id
    as MTProto lists it, and `found` by its name as the Bot API lists it in the
    same order, with its notes as `reader` of `packs.notes` reads them.'''
    if (s := _sticker_set(m)) is None or (doc := m.sticker) is None:
        return None
    r = sets[s.id]
    name = r.set.short_name
    number = next((i for i, d in enumerate(r.documents) if d.id == doc.id), None)
    stickers = () if (p := found[name]) is None else p.stickers
    unique_id = (
        stickers[number].file_unique_id if number is not None and number < len(stickers) else None
    )
    noted = {} if unique_id is None else packs.notes((unique_id,), reader).get(unique_id, {})
    return packs.place(name, number, noted)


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

    def chat(self, chat_id: int) -> MtprotoChat:
        return MtprotoChat(self, chat_id)

    async def entity(self, id: int, username: str | None = None) -> EntityLike:
        '''The peer of a Bot API `id`, which Telethon resolves only from its cache
        of access hashes, from `username`, or after fetching the dialogs fills
        the cache.'''
        try:
            return await self.client.get_input_entity(id)
        except ValueError:
            if username:
                return await self.client.get_input_entity(username)
            await self.client.get_dialogs()
            return await self.client.get_input_entity(id)

    async def _sticker_set(self, s: InputStickerSetID) -> StickerSet:
        return cast('StickerSet', await self.client(GetStickerSetRequest(s, 0)))

    async def describe(
        self, msgs: Iterable[Message], reader: AgentKey | None, *, topics: bool = False
    ) -> list[Fields]:
        '''`msgs` as `reader` of `packs.notes` reads them, each with its forum
        topic when `topics` holds.'''
        msgs = list(msgs)
        ids = {s.id: s for m in msgs if (s := _sticker_set(m)) is not None}
        sets = dict(
            zip(ids, await asyncio.gather(*map(self._sticker_set, ids.values())), strict=True)
        )
        found = await packs.fetch(r.set.short_name for r in sets.values())
        return [_describe(m, _place(m, sets, found, reader), topics=topics) for m in msgs]

    async def peer(self, chat: str) -> EntityLike:
        '''The peer of `chat`, a username or a Bot API id.'''
        if chat.removeprefix('-').isdigit():
            return await self.entity(int(chat))
        return await self.client.get_input_entity(chat)

    async def document(self, address: str) -> Document:
        '''The sticker at `address`, written as `<pack>/<number>`, in the order
        that the Bot API lists the pack in too.'''
        name, _, number = address.rpartition('/')
        r = cast(
            'StickerSet', await self.client(GetStickerSetRequest(InputStickerSetShortName(name), 0))
        )
        if not (number.isdigit() and int(number) < len(r.documents)):
            raise ValueError(f'No sticker {address}.')
        return cast('Document', r.documents[int(number)])

    async def sticker(self, document_id: int, s: InputStickerSetID) -> Sticker:
        '''The sticker of a document in the pack `s` as the Bot API sees it,
        whose pack lists its stickers in the order that MTProto does.'''
        r = await self._sticker_set(s)
        i = next(i for i, d in enumerate(r.documents) if d.id == document_id)
        return (await bot.get_sticker_set(r.set.short_name)).stickers[i]

    async def _profile(self, peer: EntityLike) -> Fields:
        fields: Fields = {}
        if not isinstance(get_peer(peer), PeerUser):
            # pyright infers `None` from the end of the unannotated helper, which raises there.
            channel = cast('TypeInputChannel', get_input_channel(peer))
            r = await self.client(GetFullChannelRequest(channel))
            if about := r.full_chat.about:
                fields['bio'] = visible(about)
            return fields
        r = await self.client(GetFullUserRequest(get_input_user(peer)))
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

    def profile_tool(
        self, author: Callable[[int], Awaitable[EntityLike]]
    ) -> SdkMcpTool[MessageArgs]:
        '''The tool that shows the profile of the peer that `author` finds for a
        message id.'''

        @tool(
            'profile',
            'Show the profile of the sender of a message, or of the original author of a '
            'forwarded message, with their profile photo.',
            MessageArgs,
        )
        async def profile(args: MessageArgs) -> ToolResult:
            peer = await author(args['message_id'])
            content: list[Fields] = [
                {'type': 'text', 'text': json.dumps(await self._profile(peer), ensure_ascii=False)}
            ]
            # Telethon documents `bytes` as a `file` that returns the photo itself,
            # which its annotations leave out.
            data = cast('bytes | None', await self.client.download_profile_photo(peer, bytes))  # pyright: ignore[reportArgumentType]
            # Telegram keeps profile photos at 640 pixels or less, far below `IMAGE_LIMIT`.
            if data is not None:
                content += image(data, 'image/jpeg')['content']
            return {'content': content}

        return profile

    async def web_page(self, url: str) -> WebPage | None:
        '''The link preview that Telegram makes for `url`, if any.'''
        for _ in range(PREVIEW_TRIES):
            r = cast('WebPagePreview', await self.client(GetWebPagePreviewRequest(url)))
            match r.media:
                case MessageMediaWebPage(webpage=WebPagePending()):
                    await asyncio.sleep(PREVIEW_WAIT)
                case MessageMediaWebPage(webpage=WebPage() as w):
                    return w
                case _:
                    return None
        return None

    async def _file(
        self, doc: Photo | Document, file: type[bytes] | str, thumb: int | None = None
    ) -> bytes | str | None:
        # Telethon also downloads a `Photo` or a `Document` itself, and returns
        # its bytes for `file=bytes`, which its annotations leave out.
        data = await self.client.download_media(doc, file, thumb=thumb)  # pyright: ignore[reportArgumentType]
        return cast('bytes | str | None', data)

    async def page_media(self, url: str, frames: int | None, save: Path | None) -> ToolResult:
        '''Show the photo or the document of the link preview of `url` as the
        media tool shows a file, and save it at `save` with its extension.'''
        if (w := await self.web_page(url)) is None or (doc := _page_file(w)) is None:
            return error('The preview of the link has no media.')
        f = File(doc)

        async def download() -> bytes:
            if not isinstance(data := await self._file(doc, bytes), bytes):
                raise RuntimeError(f'Telethon downloaded nothing from the preview of {url}')
            return data

        async def thumbnail() -> bytes | None:
            return data if isinstance(data := await self._file(doc, bytes, -1), bytes) else None

        shown = await show(*_page_kind(doc), f.size, download, thumbnail, frames)
        if save is None:
            return shown
        return saved(await self._file(doc, f'{save}{f.ext}'), shown)


class MtprotoChat:
    '''The `History` of one chat over MTProto, whose message ids are the ones
    that `USER_ID` sees.'''

    __slots__ = ('mtproto', 'client', 'chat_id')

    def __init__(self, mtproto: Mtproto, chat_id: int):
        self.mtproto = mtproto
        self.client = mtproto.client
        self.chat_id = chat_id

    async def _entity(self) -> EntityLike:
        return await self.mtproto.entity(self.chat_id)

    def _unread(self) -> tuple[int, frozenset[int]]:
        '''The id right before the earliest message that `/since` lets the
        sessions of the chat read, and the ids of the later messages that they
        read past, both as the database holds them now. A session learns of
        neither, so a listing ends at the earliest message as it does at the
        first one of a chat, and each other message reads as a missing one.'''
        return (db.ai_since(self.chat_id) or 1) - 1, db.ai_hidden(self.chat_id)

    async def missed(self, after: int, before: int) -> tuple[list[Fields], bool]:
        start, hidden = self._unread()
        after = max(after, start)
        # Telethon counts a hidden message toward `limit`.
        limit = MISSED_LIMIT + 1 + sum(after < id < before for id in hidden)
        msgs = [
            m
            async for m in self.client.iter_messages(
                await self._entity(), limit=limit, min_id=after, max_id=before
            )
            if m.id not in hidden
        ]
        shown = await self.mtproto.describe(reversed(msgs[:MISSED_LIMIT]), None)
        return shown, len(msgs) > MISSED_LIMIT

    async def counterpart(self, sender: int, date: datetime, text: str) -> tuple[int, int | None]:
        '''The id and the `reply_to` of the message with `text` that `sender`
        sent at `date`, such as a guest message that the peer of `USER_ID` sent,
        whose ids the Bot API gives as the account of the peer numbers them.'''
        found: list[Message] = []
        async for m in self.client.iter_messages(
            await self._entity(), offset_date=date + timedelta(seconds=1)
        ):
            if m.date is None or m.date < date:
                break
            if m.sender_id == sender and (m.message or '') == text:
                found.append(m)
        match found:
            case [m]:
                header = m.reply_to
                return m.id, (
                    header.reply_to_msg_id if isinstance(header, MessageReplyHeader) else None
                )
            case _:
                raise LookupError(
                    f'{len(found)} messages of {sender} at {date} with its text in chat '
                    f'{self.chat_id}'
                )

    async def sent_between(self, after: int, start: float, end: float) -> int:
        '''The id of the message that the bot sent after the message `after`
        between the Unix times `start` and `end`, such as the guest answer of a
        call in that time, whose id the Bot API gives as the account of the
        caller numbers it.'''
        found = [
            m.id
            async for m in self.client.iter_messages(
                await self._entity(), limit=CHUNK, min_id=after
            )
            if m.sender_id == bot.bot.id
            and m.date is not None
            and start - CLOCK_SECS <= m.date.timestamp() <= end + CLOCK_SECS
        ]
        match found:
            case [id]:
                return id
            case _:
                raise LookupError(
                    f'{len(found)} messages of the bot after {after} between {start:.0f} and '
                    f'{end:.0f} in chat {self.chat_id}'
                )

    async def _message(self, message_id: int) -> Message:
        start, hidden = self._unread()
        if message_id > start and message_id not in hidden:
            # The signature names the raw `types.Message`, which Telethon replaces
            # with `patched.Message` on import.
            m = cast(
                'Message | None',
                await self.client.get_messages(await self._entity(), ids=message_id),
            )
            if m is not None:
                return m
        raise ValueError(f'No message {message_id} in this chat.')

    async def _sender(self, message_id: int) -> EntityLike:
        if (peer := await (await self._message(message_id)).get_input_sender()) is None:
            raise ValueError(f'Message {message_id} has no sender.')
        return peer

    async def _author(self, message_id: int) -> EntityLike:
        if (f := (await self._message(message_id)).forward) is None:
            return await self._sender(message_id)
        if (peer := await f.get_input_sender() or await f.get_input_chat()) is None:
            raise ValueError(f'The original author of message {message_id} is hidden.')
        return peer

    async def payload(self, message_id: int) -> StickerPayload[Sticker] | Dice:
        m = await self._message(message_id)
        if (d := m.dice) is not None:
            return Dice(d.value, d.emoticon)
        # Telegram identifies other media by the account that reads it, and
        # these differ between MTProto and the Bot API.
        if (doc := m.sticker) is None or (s := _sticker_set(m)) is None:
            raise ValueError(
                f'Message {message_id} has no sticker of a pack. Save its media with the '
                'media tool and send its file.'
            )
        return StickerPayload(await self.mtproto.sticker(doc.id, s))

    def tools(
        self, cwd: str, known: Callable[[], Awaitable[Known]], latest: Callable[[], int]
    ) -> list[Tool]:
        client = self.client
        chat_id = self.chat_id
        save_dir = Path(cwd, SAVE_DIR)

        @tool(
            'chat',
            'Read messages of the current chat, ending before `before_id` '
            'or at the message you answer. With `query`, read only the messages that '
            "Telegram's search matches with it, and with `from_message_id`, only those "
            'of the sender of that message. With only `message_id`, read that one message in '
            'full, even when it is newer than the message you answer.',
            ChatArgs,
        )
        async def chat(args: ChatArgs) -> ToolResult:
            if (id := alone(args)) is not None:
                shown = await self.mtproto.describe([await self._message(id)], None)
                return {'content': [full(shown)]}
            entity = await self._entity()
            limit = min(args.get('limit', 50), HISTORY_LIMIT)
            sender = from_user = None
            if (id := args.get('from_message_id')) is not None:
                peer = await self._sender(id)
                sender = get_peer_id(peer)
                # In a private chat, Telethon leaves `from_user` out of the request,
                # filters each chunk locally and stops at a chunk without a match.
                if not isinstance(get_peer(entity), PeerUser):
                    from_user = peer
            msgs: list[Message] = []
            start, hidden = self._unread()
            end = latest() + 1
            offset = min(args.get('before_id', end), end)
            cut = False
            for _ in range(SCAN_CHUNKS):
                chunk = cast(
                    'list[Message]',
                    await client.get_messages(
                        entity,
                        limit=CHUNK,
                        offset_id=offset,
                        min_id=start,
                        search=args.get('query'),
                        from_user=from_user,
                    ),
                )
                msgs += (
                    m
                    for m in chunk
                    if m.id not in hidden and (sender is None or m.sender_id == sender)
                )
                if len(msgs) >= limit or len(chunk) < CHUNK:
                    break
                offset = chunk[-1].id
            else:
                cut = True
            shown = await self.mtproto.describe(reversed(msgs[:limit]), None)
            content = [await listing(shown, known)]
            if cut:
                content.append(
                    {
                        'type': 'text',
                        'text': f'Stopped at message {offset} after scanning '
                        f'{SCAN_CHUNKS * CHUNK} messages, where `before_id` continues.',
                    }
                )
            return {'content': content}

        @tool('media', MEDIA_DESCRIPTION, MediaArgs)
        async def media(args: MediaArgs) -> ToolResult:
            m = await self._message(args['message_id'])
            if (f := m.file) is None:
                return error('The message has no media.')
            shown = await show(
                _kind(m),
                _mime(m, f),
                f.size,
                lambda: _download(m),
                lambda: m.download_media(file=bytes, thumb=-1),
                args.get('frames'),
            )
            if not args.get('save'):
                return shown
            save_dir.mkdir(exist_ok=True)
            return saved(
                await m.download_media(file=str(save_dir / f'{chat_id}_{m.id}{f.ext}')), shown
            )

        return [chat, media, self.mtproto.profile_tool(self._author)]


mtproto = (
    Mtproto(session, int(os.environ['TELETHON_API_ID']), os.environ['TELETHON_API_HASH'])
    if (session := os.environ.get('TELETHON_SESSION'))
    else None
)
