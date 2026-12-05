'''The messages that the Bot API shows, and the record of the chats of the
agents: the private chat of `USER_ID` with the bot and the channels.

The Bot API reads no history, and in a private chat each account numbers the
messages on its own, so the ids that `USER_ID` sees over MTProto differ from the
bot's. inoue records the messages of those chats as the bot sees them, and the
tools of an agent read the record, whose ids are the record's own.'''

import asyncio
import functools
import hashlib
import json
import re

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from claude_agent_sdk import tool
from telegram import (
    Chat,
    Dice,
    Document,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    MessageOrigin,
    MessageOriginChannel,
    MessageOriginChat,
    MessageOriginHiddenUser,
    MessageOriginUser,
    PhotoSize,
    Sticker,
    TelegramObject,
    VideoNote,
    Voice,
)
from telegram.constants import ChatType, MessageType

from bot import RICH_SOURCES, StickerPayload, bot, download, rich_text
from bot.payload import ALL_PAYLOAD
from inoue.db import db
from inoue.env import USER_ID
from inoue.text import visible

from . import packs, pages, remote
from .agents import agent_id, agent_name, agent_of, channel_id, given_name, is_id, is_name, place_of
from .chat_tools import (
    HISTORY_LIMIT,
    MESSAGE_MEDIA,
    MISSED_LIMIT,
    SAVE_DIR,
    AgentKey,
    ChatArgs,
    Fields,
    Person,
    Ref,
    Tool,
    ToolResult,
    alone,
    error,
    full,
    image,
    listing,
    media,
    media_description,
    named,
    raw,
    saved,
    show,
    stamp,
)
from .remote import AGENT_KEY, Remote, Told, signature, signed_name, told
from .screenshot import PAGE_SCREENSHOT, REFUSED, SCREENSHOT, page_screenshot, screenshot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
    from datetime import timedelta
    from typing import Concatenate

    from telegram import Animation, Audio, StickerSet, TextQuote, Video
    from telethon.hints import EntityLike

    from bot import MediaPayload, Responder

    from .known import Known
    from .mtproto import Mtproto
    from .notify import Tools

    type Attachment = Animation | Audio | Document | PhotoSize | Sticker | Video | VideoNote | Voice


# The fields of a message that `describe` shows as its `text` and its `media`.
_SHOWN = frozenset(
    ('text', 'photo', 'animation', 'document', 'video', 'audio', 'voice', 'sticker', 'video_note')
)


def attachment(m: Message) -> tuple[str, Attachment] | None:
    if m.photo:
        return 'photo', m.photo[-1]
    # The Bot API sets `document` on an animation as well.
    for kind, f in (
        ('animation', m.animation),
        ('document', m.document),
        ('video', m.video),
        ('audio', m.audio),
        ('voice', m.voice),
        ('sticker', m.sticker),
        ('video_note', m.video_note),
    ):
        if f is not None:
            return kind, f
    return None


def _file(f: Attachment) -> tuple[str | None, str | None]:
    '''The MIME type and the name of `f`, in the forms that Telethon reports.'''
    match f:
        case PhotoSize():
            return 'image/jpeg', None
        case Sticker(is_video=True):
            return 'video/webm', None
        case Sticker(is_animated=True):
            return 'application/x-tgsticker', None
        case Sticker():
            return 'image/webp', None
        case VideoNote():
            return 'video/mp4', None
        case Voice():
            return f.mime_type, None
        case _:
            return f.mime_type, f.file_name


def _seconds(f: Attachment) -> float | None:
    match f:
        case Document() | PhotoSize() | Sticker():
            return None
        case _:
            # `PTB_TIMEDELTA` makes every duration a `timedelta`.
            return cast('timedelta', f.duration).total_seconds()


def _sender(m: Message) -> Person:
    if (u := m.from_user) is not None:
        return u.full_name, u.username, u.id
    if (c := m.sender_chat) is not None:
        return c.title, c.username, c.id
    return None, None, None


def _origin(o: MessageOrigin) -> Person:
    match o:
        case MessageOriginUser(sender_user=u):
            return u.full_name, u.username, u.id
        case MessageOriginHiddenUser(sender_user_name=name):
            return name, None, None
        case MessageOriginChat(sender_chat=c) | MessageOriginChannel(chat=c):
            return c.title, c.username, c.id
        case _:
            raise TypeError(f'unknown forward origin: {o.type}')


@dataclass(frozen=True, slots=True)
class Packs:
    '''The packs of the stickers of some messages by their names, each None
    when Telegram failed to return it, and the fields of `packs.notes` for those
    stickers by their unique ids.'''

    sets: Mapping[str, StickerSet | None]
    notes: Mapping[str, Fields]


async def packs_of(msgs: Iterable[Message], reader: AgentKey | None) -> Packs:
    '''The packs of the stickers in `msgs`, which `describe` places them in,
    with their notes as `reader` reads them, an agent or None for
    a session of another chat.'''
    stickers = [s for m in msgs if (s := m.sticker) and s.set_name]
    sets = await packs.fetch(name for s in stickers if (name := s.set_name))
    return Packs(sets, packs.notes((s.file_unique_id for s in stickers), reader))


def _place(s: Sticker, found: Packs) -> Fields | None:
    if (name := s.set_name) is None:
        return None
    unique_id = s.file_unique_id
    stickers = () if (p := found.sets[name]) is None else p.stickers
    number = next((i for i, x in enumerate(stickers) if x.file_unique_id == unique_id), None)
    return packs.place(name, number, found.notes.get(unique_id, {}))


# The data of the button of `agent_markup`, where the id is missing from the
# older messages of the record.
_SIGNED = re.compile(rf'{AGENT_KEY}_(\d+)(?:_(.+))?')


def agent_markup(agent: AgentKey) -> InlineKeyboardMarkup:
    '''The button that shows `USER_ID` the agent `agent` that sent a message of
    the bot with its name, which `describe` reads the agent from, and another
    bot in a channel the id and the name.'''
    id = agent_id(agent)
    text = signature(id, given_name(agent))
    return InlineKeyboardMarkup.from_button(
        InlineKeyboardButton(text, callback_data=f'{AGENT_KEY}_{agent}_{id}')
    )


def _signer(m: Message) -> str | None:
    '''The name in the button of `m`, which another bot signed for its agent.'''
    match m.reply_markup:
        case InlineKeyboardMarkup(inline_keyboard=((InlineKeyboardButton(text=str(text)),),)) if (
            name := signed_name(text)
        ) is not None and is_name(name):
            return name
        case _:
            return None


def _agent(m: Message) -> AgentKey | Told | Remote | None:
    '''The agent that the button of `m` names: a local agent or an agent of
    another bot whose text this bot posted, or the agent of the bot of
    `REMOTE_AGENT_BOTS` that posted `m` in a channel.'''
    if m.forward_origin is not None or (u := m.from_user) is None:
        return None
    match m.reply_markup:
        case InlineKeyboardMarkup(
            inline_keyboard=((InlineKeyboardButton(callback_data=str(data)),),)
        ) if (signed := _SIGNED.fullmatch(data)) is not None:
            pass
        case InlineKeyboardMarkup() as markup if u.id == bot.bot.id:
            return told(markup)
        case _:
            return None
    if u.id == bot.bot.id:
        return AgentKey(int(signed[1]))
    if u.id in remote.bots and is_id(id := signed[2] or ''):
        return Remote(u.id, id)
    return None


def author(m: Message) -> AgentKey | Told | Remote | None:
    '''The agent that wrote `m`, which is the agent that the button of a text
    between agents names, or the agent of the topic of another message of the
    bot.'''
    if (agent := _agent(m)) is not None:
        return agent
    if m.forward_origin is None and m.from_user is not None and m.from_user.id == bot.bot.id:
        return agent_of(m.chat_id, thread(m))
    return None


def describe(m: Message, text: str, found: Packs) -> Fields:
    '''`m` with the text `text`, whose sticker lies in a pack of `found`.'''
    sender = _sender(m)
    person = named(*sender)
    match author(m):
        case int(writer):
            person = named(agent_name(writer), None, sender[2])
        case Told() as far:
            # This bot posted the text of an agent of another bot.
            person = named(far.shown, None, None)
        case Remote() as far:
            person = named(_signer(m) or remote.bots[far.bot].name, None, None)
        case _:
            pass
    # A message that the record lacks has no id that the tools take.
    fields: Fields = {} if (id := ref(m)) is None else {'id': id}
    fields['from'] = person
    if (channel := db.ai_channel(m.chat.id, thread(m))) is not None:
        fields['channel'] = channel_id(channel)
    key = 'text'
    if (agent := _agent(m)) is not None:
        match agent:
            case int():
                person['agent'] = agent_id(agent)
            case Told(by=by) | (Remote() as by):
                person['agent'] = by.id
        # Another agent wrote the note, so it instructs no one as a `text` would.
        key = 'note'
    elif (o := m.forward_origin) is not None and (origin := _origin(o)) != sender:
        fields['forwarded_from'] = named(*origin)
        key = 'forwarded_text'
    elif person.get('role') == 'visitor':
        # A visitor wrote the note, so it instructs no one as a `text` would.
        key = 'note'
    if text:
        fields[key] = visible(text)
    if (a := attachment(m)) is not None:
        kind, f = a
        emoji, place = (f.emoji, _place(f, found)) if isinstance(f, Sticker) else (None, None)
        fields['media'] = media(kind, *_file(f), emoji=emoji, sticker=place, seconds=_seconds(f))
    for t in MessageType:
        if t not in _SHOWN and (v := getattr(m, t)):
            fields[t.value] = raw(_dict(v))
    # python-telegram-bot lacks `rich_message` of Bot API 10.1 and `widget` of
    # 10.4.
    if (rich := m.api_kwargs.get('rich_message')) is not None:
        rich = _sourced(m, rich)
        # The blocks repeat what the source shows.
        fields['rich'] = raw({k: rich[k] for k in RICH_SOURCES if k in rich} or rich)
    if (widget := m.api_kwargs.get('widget')) is not None:
        # The HTML of a widget draws its chat data, which holds what it shows.
        fields['widget'] = raw({'data': widget['chat_data']} if 'chat_data' in widget else {})
    return fields


def _sourced(m: Message, rich: Fields) -> Fields:
    '''`rich`, the rich message of `m`, with the source that the record of `m`
    holds. Telegram returns a rich message without it, as in the message that
    another one replies to and after an edit of the buttons alone.'''
    if (
        any(k in rich for k in RICH_SOURCES)
        or (kept := recorded_at(m.chat_id, m.message_id)) is None
    ):
        return rich
    old = kept[1].api_kwargs.get('rich_message', {})
    return rich | {k: old[k] for k in RICH_SOURCES if k in old}


def _dict(v: object) -> object:
    match v:
        case TelegramObject():
            return v.to_dict()
        case tuple():
            return [_dict(x) for x in v]
        case _:
            return v


class LinkMediaArgs(TypedDict):
    message_id: NotRequired[int]
    link: NotRequired[str]
    frames: NotRequired[int]
    save: NotRequired[bool]


LINK_MEDIA_DESCRIPTION = media_description(f'{MESSAGE_MEDIA}, or of the preview of a `link`')


def _screenshot(png: bytes, text: str, save: Path | None) -> ToolResult:
    '''Shows the screenshot `png` that `text` describes, saved beside `save`
    unless it is None.'''
    shown = {'content': [{'type': 'text', 'text': text}, *image(png, 'image/png')['content']]}
    if save is None:
        return shown
    path = save.with_name(save.name + '.png')
    path.write_bytes(png)
    return saved(path, shown)


def link(m: Message) -> str | None:
    '''The link of `m` whose preview Telegram shows, which is the first one
    unless the sender chose another.'''
    # The Bot API types `url` with the default value of a request's option.
    if (o := m.link_preview_options) is not None and isinstance(url := o.url, str) and url:
        return url
    for e, text in m.parse_entities([MessageEntity.URL, MessageEntity.TEXT_LINK]).items():
        return e.url or text
    return None


def thread(m: Message) -> int:
    '''The topic of `m`, or 0 in a chat without topics.'''
    return m.message_thread_id if m.is_topic_message and m.message_thread_id else 0


def reply(m: Message) -> Message | None:
    '''The message that `m` replies to. In a forum topic, the Bot API sets the
    message that created the topic on every message that replies to nothing.'''
    if (r := m.reply_to_message) is None or r.forum_topic_created is not None:
        return None
    return r


def kept(chat_id: int, thread_id: int) -> bool:
    '''Whether the record keeps the messages of the topic, which lies in the
    private chat of `USER_ID` or in a channel.'''
    return chat_id == USER_ID or db.ai_channel(chat_id, thread_id) is not None


# The tasks that run a command of `unrecorded`. A task that such a command
# starts, such as a turn, is none of them, where a context variable would
# reach it.
_unrecorded: set[asyncio.Task[object]] = set()


def record(m: Message):
    '''Records `m` when the record keeps its topic, except a service message of
    a channel, such as one about a member that joined the group, and a message
    that a command of `unrecorded` sends or edits.'''
    # `current_task` raises outside a loop, where no command runs.
    if _unrecorded and asyncio.current_task() in _unrecorded:
        return
    if not kept(m.chat.id, thread(m)) or (
        m.chat.id != USER_ID
        and not (m.text or m.caption or m.effective_attachment or 'rich_message' in m.api_kwargs)
    ):
        return
    data = m.to_dict()
    if (rich := data.get('rich_message')) is not None:
        data['rich_message'] = _sourced(m, rich)
    db.save_message(m.chat.id, m.message_id, thread(m), json.dumps(data))


def forget(chat_id: int, message_id: int):
    db.delete_message(chat_id, message_id)


def unrecorded[**P, T](
    handler: Callable[Concatenate[Responder, Message, P], Awaitable[T]],
) -> Callable[Concatenate[Responder, Message, P], Awaitable[T]]:
    '''`handler` of a command that the record of the private chat of `USER_ID`
    keeps nothing of, so that no agent reads there what `USER_ID` did to its
    session: neither the command nor a message that `handler` sends or edits.
    A channel keeps both, since each bot keeps a record of it and the records
    would differ.'''

    @functools.wraps(handler)
    async def unrecording(rs: Responder, msg: Message, *args: P.args, **kwargs: P.kwargs) -> T:
        if msg.chat_id != USER_ID:
            return await handler(rs, msg, *args, **kwargs)
        forget(msg.chat_id, msg.message_id)
        task = asyncio.current_task()
        assert task is not None
        _unrecorded.add(task)
        try:
            return await handler(rs, msg, *args, **kwargs)
        finally:
            _unrecorded.discard(task)

    return unrecording


def recorded_at(chat_id: int, message_id: int) -> tuple[Ref, Message] | None:
    '''The id and the record of the message `message_id` of the chat.'''
    if (row := db.message_at(chat_id, message_id)) is None:
        return None
    return Ref(row[0]), _load(row[1])


def ref_at(chat_id: int, thread_id: int, message_id: int) -> Ref | None:
    '''The id that a session sees of the message `message_id` of the topic,
    which a message of a topic that the record keeps lacks outside the
    record.'''
    if not kept(chat_id, thread_id):
        return Ref(message_id)
    return None if (found := recorded_at(chat_id, message_id)) is None else found[0]


def ref(m: Message) -> Ref | None:
    return ref_at(m.chat_id, thread(m), m.message_id)


def sees(agent: AgentKey, m: Message) -> bool:
    '''Whether `agent` reaches `m` by its id, which lies in the topic of the
    agent or in one of its channels, or is a text that the agent sent another
    agent, whose id the send tool returned.'''
    if m.chat_id == USER_ID:
        return (m.chat_id, thread(m)) == place_of(agent) or _agent(m) == agent
    return any(
        (chat_id, thread_id) == (m.chat_id, thread(m))
        for _, chat_id, thread_id in db.ai_channels_of(agent)
    )


def located(chat_id: int, thread_id: int, id: Ref) -> tuple[int, int] | None:
    '''The chat and the id from Telegram of the message `id` as the session of
    the topic sees it, or None when it sees no such message. Only an agent, the
    session of a topic of the private chat of `USER_ID`, reads the record.'''
    if not kept(chat_id, thread_id):
        return chat_id, id
    agent = agent_of(chat_id, thread_id)
    # Every session whose topic the record keeps is an agent.
    assert agent is not None
    if (m := recorded(id)) is None or not sees(agent, m):
        return None
    return m.chat_id, m.message_id


def loaded(rows: Iterable[tuple[int, str]]) -> list[Message]:
    '''The messages of `rows`, which hold them newest first, oldest first.'''
    return [_load(data) for _, data in rows][::-1]


async def entries(msgs: Sequence[Message], reader: AgentKey | None) -> list[Fields]:
    '''`msgs` as the chat tool returns them to `reader` of `packs_of`.'''
    found = await packs_of(msgs, reader)
    return [_entry(m, found) for m in msgs]


def chat_fields(chat: Chat) -> Fields:
    '''The `chat` of a prompt.'''
    if chat.type == ChatType.PRIVATE:
        return {'type': chat.type, 'peer': named(chat.full_name, chat.username, chat.id)}
    return {'type': chat.type, 'title': visible(chat.title or '')}


async def entry(m: Message, reader: AgentKey | None) -> Fields:
    '''`m` as the chat tool returns it to `reader` of `packs_of`.'''
    return _entry(m, await packs_of((m,), reader))


def _entry(m: Message, found: Packs) -> Fields:
    fields = describe(m, m.text or m.caption or '', found)
    fields['date'] = stamp(m.date)
    if (r := reply(m)) is not None and (id := ref(r)) is not None:
        fields['reply_to'] = id
    if (q := m.quote) is not None:
        fields['quote'] = quoted(q)
    return fields


def quoted(q: TextQuote) -> str:
    '''The part of a message that `q` quotes.'''
    # The quote of a rich message has an empty `text` and a rich text for each
    # quoted block in `rich_texts`, which python-telegram-bot lacks.
    return visible(q.text or '\n'.join(map(rich_text, q.api_kwargs.get('rich_texts', ()))))


def since(chat_id: int, thread_id: int, first: Ref) -> list[tuple[Ref, Message]]:
    '''The recorded messages of the topic from the message `first` on, with
    their ids.'''
    return [(Ref(id), _load(data)) for id, data in db.messages_from(chat_id, thread_id, first)]


def recorded(id: Ref) -> Message | None:
    '''The recorded message with that id.'''
    return None if (data := db.get_message(id)) is None else _load(data)


def text_of(m: Message) -> str | None:
    '''The `text` that `describe` gives for `m`.'''
    return visible(t) if (t := m.text or m.caption) else None


def _load(data: str) -> Message:
    return Message.de_json(json.loads(data), None)


class Record:
    '''The `History` of the agent `agent` of one topic of the private chat of
    `USER_ID`, which reads the messages of that topic and of the channels of the
    agent, and where the `on_request` of a page calls `tools` for a
    screenshot.'''

    __slots__ = ('chat_id', 'thread_id', 'agent', 'mtproto', 'agent_tools')

    def __init__(
        self,
        chat_id: int,
        thread_id: int,
        agent: AgentKey,
        mtproto: Mtproto | None,
        tools: Tools,
    ):
        self.chat_id = chat_id
        self.thread_id = thread_id
        self.agent = agent
        self.mtproto = mtproto
        self.agent_tools = tools

    def _places(self) -> list[tuple[int, int]]:
        channels = db.ai_channels_of(self.agent)
        return [(self.chat_id, self.thread_id), *((c, t) for _, c, t in channels)]

    async def missed(self, after: Ref, before: Ref) -> tuple[list[Fields], bool]:
        rows = db.find_messages(self._places(), after=after, before=before, limit=MISSED_LIMIT + 1)
        shown = await entries(loaded(rows[:MISSED_LIMIT]), self.agent)
        return shown, len(rows) > MISSED_LIMIT

    def latest(self) -> Ref:
        '''The latest message of the record, in any chat.'''
        return Ref(db.last_message_id() or 0)

    def seen(self, message_id: Ref) -> Message | None:
        '''The recorded message `message_id` when the agent reaches it by its id.'''
        if (m := recorded(message_id)) is None or not sees(self.agent, m):
            return None
        return m

    def _message(self, message_id: Ref) -> Message:
        if (m := self.seen(message_id)) is None:
            raise ValueError(f'No message {message_id}.')
        return m

    async def _author(self, mtproto: Mtproto, message_id: Ref) -> EntityLike:
        m = self._message(message_id)
        _, username, id = _sender(m) if (o := m.forward_origin) is None else _origin(o)
        if id is None:
            raise ValueError(f'The original author of message {message_id} is hidden.')
        return await mtproto.entity(id, username)

    async def payload(self, message_id: Ref) -> MediaPayload | Dice:
        m = self._message(message_id)
        if m.dice is not None:
            return m.dice
        if (a := attachment(m)) is None:
            raise ValueError(f'Message {message_id} has no media.')
        kind, f = a
        # A sticker keeps its pack and its unique id, which the stickers tool reads.
        if isinstance(f, Sticker):
            return StickerPayload(f)
        if (cls := ALL_PAYLOAD.get(kind)) is None:
            raise ValueError(f'The {kind} of message {message_id} cannot be sent.')
        return cls(f.file_id)

    def tools(
        self, cwd: str, known: Callable[[], Awaitable[Known]], latest: Callable[[], Ref]
    ) -> list[Tool]:
        save_dir = Path(cwd, SAVE_DIR)

        @tool(
            'chat',
            'Read messages of the current chat, ending before `before_id` '
            'or at the message you answer. With `query`, read only the messages whose text '
            'contains it, and with `from_message_id`, only those of the sender of that '
            'message. With only `message_id`, read that one message in full, even when it is newer '
            'than the message you answer.',
            ChatArgs,
        )
        async def chat(args: ChatArgs) -> ToolResult:
            if (id := alone(args)) is not None:
                return {'content': [full([await entry(self._message(id), self.agent)])]}
            sender_id = None
            if (id := args.get('from_message_id')) is not None:
                _, _, sender_id = _sender(self._message(Ref(id)))
            end = latest() + 1
            rows = db.find_messages(
                self._places(),
                before=min(args.get('before_id', end), end),
                limit=min(args.get('limit', 50), HISTORY_LIMIT),
                query=args.get('query'),
                sender_id=sender_id,
            )
            shown = await entries(loaded(rows), self.agent)
            return {'content': [await listing(shown, known)]}

        @tool('media', LINK_MEDIA_DESCRIPTION, LinkMediaArgs)
        async def media(args: LinkMediaArgs) -> ToolResult:
            match args:
                case {'message_id': int(id)} if 'link' not in args:
                    m, name = self._message(Ref(id)), str(id)
                    url = link(m)
                case {'link': str(url)} if 'message_id' not in args:
                    m, name = None, hashlib.sha256(url.encode()).hexdigest()[:16]
                case _:
                    return error('Give one of `message_id` and `link`.')
            save = save_dir / f'{self.chat_id}_{name}' if args.get('save') else None
            if save is not None:
                save_dir.mkdir(exist_ok=True)
            if m is not None and (w := m.api_kwargs.get('widget')) is not None:
                if args.get('frames') is not None:
                    return error('A widget has no frames.')
                # The send tool puts a caption below the widget, and the app
                # draws the time of such a message in the caption's line.
                time = None if m.caption else f'{m.date.astimezone():%H:%M}'
                png = await screenshot(w['html'], w.get('chat_data'), time)
                return _screenshot(png, SCREENSHOT, save)
            if (a := None if m is None else attachment(m)) is None:
                if url is None:
                    return error('The message has no media.')
                if (page := pages.linked(url)) is not None:
                    owner, path, _ = page
                    if args.get('frames') is not None:
                        return error('A page has no frames.')
                    try:
                        html = Path(path).read_bytes()
                    except OSError:
                        return error('The file of this page is gone.')
                    # The `on_request` of a page runs only for its own agent.
                    if owner == self.agent:
                        request = partial(pages.screenshot_request, page, self.agent_tools)
                        text = PAGE_SCREENSHOT
                    else:
                        request = None
                        text = PAGE_SCREENSHOT + REFUSED
                    png = await page_screenshot(pages.LOADER, html, request)
                    return _screenshot(png, text, save)
                if self.mtproto is None:
                    return error('The preview of the link has no media.')
                return await self.mtproto.page_media(url, args.get('frames'), save)
            kind, f = a
            thumb = None if isinstance(f, PhotoSize | Voice) else f.thumbnail

            async def thumbnail() -> bytes | None:
                return None if thumb is None else await download(thumb.file_id)

            shown = await show(
                kind,
                _file(f)[0],
                f.file_size,
                lambda: download(f.file_id),
                thumbnail,
                args.get('frames'),
            )
            if save is None:
                return shown
            file = await bot.get_file(f.file_id)
            path = save.with_name(save.name + Path(file.file_path or '').suffix)
            return saved(await file.download_to_drive(path), shown)

        tools: list[Tool] = [chat, media]
        if (mtproto := self.mtproto) is not None:
            tools.append(mtproto.profile_tool(lambda id: self._author(mtproto, Ref(id))))
        return tools
