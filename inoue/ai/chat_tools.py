import asyncio
import base64
import dataclasses
import io
import json

from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    NewType,
    NotRequired,
    Protocol,
    TypedDict,
    cast,
    get_type_hints,
    is_typeddict,
)

from PIL import Image, UnidentifiedImageError

from bot import bot
from inoue.env import USER_ID, VISITOR_USER_IDS
from inoue.text import tilde, visible

from . import tool_socket
from .frames import FRAMES_LIMIT, MAX_FRAMES, animated, grid

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping

    from claude_agent_sdk import SdkMcpTool
    from telegram import Dice

    from bot import MediaPayload

    from .known import Known

HISTORY_LIMIT = 200
MISSED_LIMIT = 20
# The Claude API rejects larger images.
IMAGE_LIMIT = 5 << 20
# The Claude API rejects a request that holds many images if one of them has a
# longer side, which a long session soon reaches.
IMAGE_SIDE = 2000
TEXT_LIMIT = 100_000
SAVE_DIR = 'media'

SERVER = 'telegram'
SEND_TOOL = f'mcp__{SERVER}__send'
STICKERS_TOOL = f'mcp__{SERVER}__stickers'
TOOLS = tuple(
    f'mcp__{SERVER}__{name}'
    for name in (
        'agents',
        'chat',
        'edit',
        'media',
        'name',
        'page',
        'post',
        'profile',
        'react',
        'read',
        'request',
        'schedule',
        'send',
        'stickers',
        'transcript',
    )
)


def media_description(source: str) -> str:
    '''The description of a media tool that shows the media of `source`.'''
    return (
        f'Show the media of {source}: an image or a text file as it is; a page of the Mini App, '
        'or a widget, as a screenshot; and other media as their thumbnails. With `frames`, '
        f'from 1 to {MAX_FRAMES}, show that many frames of a video, an animation or an animated '
        'sticker instead, evenly spaced over its duration in one grid image. With `save`, also '
        'save the file on the host and return its path.'
    )


MESSAGE_MEDIA = 'a message or of its link preview by `message_id`'
MEDIA_DESCRIPTION = media_description(MESSAGE_MEDIA)

# The id of a message as a session sees it: the `id` of the record for a message
# of a topic that the record keeps, the private chat of `USER_ID` or a channel,
# and the id from Telegram for one of another topic.
Ref = NewType('Ref', int)
# An agent of this bot, by the `id` of its session in `AiSession`.
AgentKey = NewType('AgentKey', int)

type ToolResult = dict[str, Any]
type Fields = dict[str, object]
# `create_sdk_mcp_server` takes tools of every argument type as `SdkMcpTool[Any]`.
type Tool = SdkMcpTool[Any]
# The names of the arguments of an object, each with those of its own object.
type Names = Mapping[str, Names | None]


class ChatArgs(TypedDict):
    before_id: NotRequired[int]
    limit: NotRequired[int]
    query: NotRequired[str]
    from_message_id: NotRequired[int]
    message_id: NotRequired[int]


class MessageArgs(TypedDict):
    message_id: int


class MediaArgs(MessageArgs):
    frames: NotRequired[int]
    save: NotRequired[bool]


class History(Protocol):
    '''The messages of one chat, which a session reads through the tools of its
    server and through the messages that each prompt carries.'''

    def missed(self, after: Ref, before: Ref) -> Awaitable[tuple[list[Fields], bool]]:
        '''The latest `MISSED_LIMIT` messages between the two ids, oldest first,
        and whether earlier ones were left out.'''
        ...

    def tools(
        self, cwd: str, known: Callable[[], Awaitable[Known]], latest: Callable[[], Ref]
    ) -> list[Tool]:
        '''The tools that read the chat up to the message `latest` returns, which
        the turn answers, so a turn reads none of its own replies.'''
        ...

    def payload(self, message_id: Ref) -> Awaitable[MediaPayload | Dice]:
        '''The media of a message, which the send tool sends again, or its
        dice, which the send tool rolls again.'''
        ...


def _names(args: type) -> Names:
    hints = get_type_hints(args)
    return {k: _names(t) if is_typeddict(t) else None for k, t in hints.items()}


def _check(args: Mapping[str, object], names: Names, inside: str | None = None):
    for k, v in args.items():
        if k not in names:
            place, owner = (
                ('', 'The tool') if inside is None else (f' in `{inside}`', f'`{inside}`')
            )
            known = ', '.join(f'`{n}`' for n in names) or 'no arguments'
            raise ValueError(f'Unknown argument `{k}`{place}. {owner} takes {known}.')
        if (inner := names[k]) is not None:
            _check(cast('Mapping[str, object]', v), inner, k)


def strict(tool: Tool) -> Tool:
    '''`tool`, which fails on an argument that its type lacks. The schema that
    claude-agent-sdk builds from a `TypedDict` lets every other name pass.'''
    names = _names(cast('type', tool.input_schema))

    async def handler(args: Mapping[str, object]) -> ToolResult:
        _check(args, names)
        return await tool.handler(args)

    return dataclasses.replace(tool, handler=handler)


def error(text: str) -> ToolResult:
    return {'content': [{'type': 'text', 'text': text}], 'is_error': True}


def image(data: bytes, mime: str) -> ToolResult:
    return {
        'content': [{'type': 'image', 'data': base64.b64encode(data).decode(), 'mimeType': mime}]
    }


def _fit(data: bytes, mime: str) -> tuple[bytes, str]:
    '''The image `data` of `mime`, shrunk to `IMAGE_SIDE` if it is larger.'''
    with Image.open(io.BytesIO(data)) as im:
        if max(im.size) <= IMAGE_SIDE:
            return data, mime
        im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        out = io.BytesIO()
        if im.has_transparency_data:
            im.save(out, 'PNG')
            return out.getvalue(), 'image/png'
        im.convert('RGB').save(out, 'JPEG', quality=90)
        return out.getvalue(), 'image/jpeg'


async def listing(entries: Iterable[Fields], known: Callable[[], Awaitable[Known]]) -> Fields:
    '''`entries` as the chat tool returns them, where a turn gets by reference
    each one that its context holds, and a note on a sticker as `true` once
    it holds the note.'''
    if not tool_socket.FROM_COMMAND.get():
        held = await known()
        entries = held.unnoted([held.fold(m) for m in entries])
    return full(entries)


async def unnoted[T](o: T, known: Callable[[], Awaitable[Known]]) -> T:
    '''`o`, a tool result, as `Known.unnoted` gives it to a turn, or whole to a
    command of a shell, whose output the context may lack.'''
    if tool_socket.FROM_COMMAND.get():
        return o
    return (await known()).unnoted(o)


def full(entries: Iterable[Fields]) -> Fields:
    return {'type': 'text', 'text': json.dumps(list(entries), ensure_ascii=False)}


def alone(args: ChatArgs) -> Ref | None:
    '''The `message_id` of `args`, which excludes every other argument.'''
    if (id := args.get('message_id')) is not None and len(args) > 1:
        raise ValueError('`message_id` cannot be combined with another argument.')
    return None if id is None else Ref(id)


async def show(
    kind: str,
    mime: str | None,
    size: int | None,
    download: Callable[[], Awaitable[bytes]],
    thumbnail: Callable[[], Awaitable[bytes | None]],
    frames: int | None,
) -> ToolResult:
    '''The tool result that shows a file of `kind`, which `download` reads,
    and whose thumbnail `thumbnail` reads, or `frames` frames of it.'''
    mime = mime or ''
    if frames is not None:
        if not animated(mime):
            return error(f'The {kind} of type {mime or "unknown"} has no frames.')
        if not 1 <= frames <= MAX_FRAMES:
            return error(f'`frames` must be from 1 to {MAX_FRAMES}.')
        if (size or 0) > FRAMES_LIMIT:
            return error(f'The {kind} has {size} bytes, over the limit of {FRAMES_LIMIT}.')
        data, times, duration = await grid(await download(), mime, frames)
        at = ', '.join(f'{t:.2f}' for t in times)
        text = f'Frames of this {kind} of {duration:.2f} s, row by row, at {at} s.'
        return {'content': [{'type': 'text', 'text': text}, *image(data, 'image/jpeg')['content']]}
    if mime.startswith('image/'):
        if (size or 0) > IMAGE_LIMIT:
            return error(f'The image has {size} bytes, over the limit of {IMAGE_LIMIT}.')
        data = await download()
        try:
            return image(*await asyncio.to_thread(_fit, data, mime))
        except UnidentifiedImageError:
            return error(f'The {mime} file is not an image.')
    if mime.startswith('text/') or mime == 'application/json':
        if (size or 0) > TEXT_LIMIT:
            return error(f'The file has {size} bytes, over the limit of {TEXT_LIMIT}.')
        text = (await download()).decode(errors='replace')
        return {'content': [{'type': 'text', 'text': text}]}
    # Telegram keeps a thumbnail of a video, an animation, a sticker and many
    # other files, as a JPEG or a WebP.
    if (thumb := await thumbnail()) is None:
        return error(f'Unsupported media type: {mime or "unknown"}.')
    # A WebP file holds `WEBP` at bytes 8 to 12 of its RIFF header.
    thumb_mime = 'image/webp' if thumb[8:12] == b'WEBP' else 'image/jpeg'
    return {
        'content': [
            {'type': 'text', 'text': f'The thumbnail of this {kind}.'},
            *image(thumb, thumb_mime)['content'],
        ]
    }


def saved(path: object, shown: ToolResult) -> ToolResult:
    return {
        'content': [{'type': 'text', 'text': f'Saved at {tilde(str(path))}.'}, *shown['content']]
    }


# `%a` follows the locale, which a library may set.
_WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')


def stamp(t: datetime) -> str:
    # The local zone is the owner's, and the CLI states today's date in it too.
    # Claude often miscounts the weekday of a date.
    t = t.astimezone()
    return f'{t:%Y-%m-%d} {_WEEKDAYS[t.weekday()]} {t:%H:%M}'


class WeekdayError(ValueError):
    '''A weekday that the date of a `stamp` does not fall on, which leaves
    open which of the two Claude meant.'''


def parse_stamp(s: str) -> datetime:
    '''The time of a `stamp`, whose weekday may be left out.'''
    day, *weekday, time = s.split()
    t = datetime.strptime(f'{day} {time}', '%Y-%m-%d %H:%M').astimezone()
    actual = _WEEKDAYS[t.weekday()]
    if weekday not in ([], [actual]):
        raise WeekdayError(f'{day} falls on {actual}.')
    return t


type Person = tuple[str | None, str | None, int | None]


def named(name: str | None, username: str | None, id: int | None) -> Fields:
    fields: Fields = {'name': visible(name or '?')}
    if username:
        fields['username'] = username
    if id == bot.bot.id:
        fields['role'] = 'bot'
    elif id == USER_ID:
        fields['role'] = 'owner'
    elif id in VISITOR_USER_IDS:
        fields['role'] = 'visitor'
    return fields


def raw(v: object) -> object:
    '''`v`, the `to_dict` of a Telegram object, as JSON with its texts visible.'''
    match v:
        case dict():
            return {k: raw(x) for k, x in v.items()}
        case list() | tuple():
            return [raw(x) for x in v]
        case str():
            return visible(v)
        case bytes():
            return v.hex()
        case datetime():
            return stamp(v)
        case _:
            return v


def media(
    kind: str,
    mime: str | None,
    name: str | None,
    *,
    emoji: str | None,
    sticker: Fields | None,
    seconds: float | None,
) -> Fields:
    '''The `media` of a message in a prompt or in the history, where `emoji` and
    `sticker`, the place of a sticker in its pack, belong to a sticker, and
    `seconds` is the duration of a voice message, an audio, a video or an
    animation.'''
    fields: Fields = {'kind': kind}
    if mime:
        fields['mime'] = mime
    if name:
        fields['name'] = name
    if emoji:
        fields['emoji'] = emoji
    if sticker is not None:
        fields |= sticker
    if seconds is not None:
        fields['seconds'] = round(seconds)
    return fields
