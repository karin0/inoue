import json
import mimetypes
import os

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool
from telegram import Dice
from telegram.constants import DiceEmoji, MessageLimit, ReactionEmoji

from bot import (
    UPLOAD_LIMIT,
    AudioPayload,
    DocumentPayload,
    MediaPayload,
    PhotoPayload,
    StickerPayload,
    VideoPayload,
)
from inoue.log import log
from inoue.text import tilde

from . import packs
from .chat_tools import ToolResult, error
from .history import describe, packs_of

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from claude_agent_sdk import SdkMcpTool
    from telegram import Message

    from .chat_tools import History


class ReactArgs(TypedDict):
    message_id: NotRequired[int]
    emoji: NotRequired[str]


class SendArgs(TypedDict):
    path: NotRequired[str]
    message_id: NotRequired[int]
    sticker: NotRequired[str]
    markdown: NotRequired[str]
    dice: NotRequired[str]
    text: NotRequired[str]


class WidgetArgs(TypedDict):
    path: str
    data: NotRequired[str]
    on_request: NotRequired[str]


class WidgetSendArgs(SendArgs):
    widget: NotRequired[WidgetArgs]


WIDGET_GUIDE = Path('inoue/ai/widget.md').resolve()

# Sends the media of a send call with its caption.
type Deliver = Callable[[Mapping[str, object], MediaPayload, str | None], Awaitable[Message | None]]
# Sends the text of a send call, which is the markdown of a rich message or the
# emoji of a dice.
type TextSender = Callable[[Mapping[str, object], str], Awaitable[Message | None]]
# Sends the widget of a send call with its HTML, its chat data, its caption and
# its `on_request`.
type WidgetSender = Callable[
    [Mapping[str, object], str, str | None, str | None, str | None], Awaitable[Message | None]
]


def payload(file: Path) -> MediaPayload[Path]:
    match mimetypes.guess_type(file)[0]:
        case 'image/jpeg' | 'image/png':
            return PhotoPayload(file)
        case 'image/webp':
            return StickerPayload(file)
        case 'video/mp4':
            return VideoPayload(file, filename=file.name)
        case str(mime) if mime.startswith('audio/'):
            return AudioPayload(file, filename=file.name)
        case _:
            return DocumentPayload(file, filename=file.name)


def host_file(cwd: str, name: str, who: str, *, allowed: bool) -> Path:
    '''The file `name` of the host for the tool call that `who` describes,
    which lies in `cwd` unless the turn is `allowed` the shell.'''
    path = Path(cwd, Path(name).expanduser())
    if not (allowed or path.resolve().is_relative_to(Path(cwd).resolve())):
        log.warning('%s: refused: %s', who, path)
        raise ValueError('This turn sends only a file in your working directory.')
    if not path.is_file():
        raise ValueError(f'No file at {tilde(path)}.')
    return path


def executable(cwd: str, name: str, who: str, *, allowed: bool) -> str:
    '''The executable file `name`, which the bot runs later, outside the turn,
    like a shell command.'''
    if not allowed:
        log.warning('%s: refused: on_request %s', who, name)
        raise ValueError('The owner did not allow shell commands in this turn.')
    path = os.path.abspath(Path(cwd, Path(name).expanduser()))
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise ValueError(f'No executable file at {tilde(path)}.')
    return path


def send_tool(
    cwd: str,
    chat_id: int,
    history: History | None,
    allowed: Callable[[], bool],
    deliver: Deliver,
    rich: TextSender,
    dice: TextSender,
    widget: WidgetSender | None,
) -> SdkMcpTool[WidgetSendArgs]:
    '''The send tool, which also sends a widget through `widget` unless it is
    None.'''
    who = f'send: {chat_id}'

    def media(name: str) -> MediaPayload:
        path = host_file(cwd, name, who, allowed=allowed())
        if (size := path.stat().st_size) > UPLOAD_LIMIT:
            raise ValueError(f'The file has {size} bytes, over the limit of {UPLOAD_LIMIT}.')
        return payload(path)

    description = (
        'Send one of these to the chat: a file on the host by its `path`; the media of a message '
        'by its `message_id`; a sticker that the stickers tool shows, as `<pack>/<number>`; a '
        '`dice` that Telegram rolls, by its emoji; or a rich message in `markdown`, which '
        'Telegram shows formatted. A WebP file is sent as a sticker. Telegram reads GitHub '
        'Flavored Markdown with `||spoiler||`, `==marked text==` and `$formula$`, so escape a '
        'literal dollar sign as `\\$`. A `path` other than a WebP file takes an optional `text` '
        f'beside it as its caption, of at most {MessageLimit.CAPTION_LENGTH} characters.'
    )
    forms = '`path`, `message_id`, `sticker`, `dice` and `markdown`'
    if widget is not None:
        description += (
            ' Or send a widget embedded inside the message, by `widget`: the HTML file at '
            '`path` with the optional `data` and `on_request`, and an optional `text` beside '
            f'`widget` as its caption. Read {tilde(WIDGET_GUIDE)} for how to write one.'
        )
        forms = '`path`, `message_id`, `sticker`, `dice`, `markdown` and `widget`'

    @tool('send', description, SendArgs if widget is None else WidgetSendArgs)
    async def send(args: WidgetSendArgs) -> ToolResult:
        caption = args.get('text')
        if caption is not None and (n := len(caption)) > MessageLimit.CAPTION_LENGTH:
            return error(
                f'The `text` has {n} characters, over the limit of {MessageLimit.CAPTION_LENGTH}.'
            )
        match args:
            case {'path': str(name)} if len(args) == 1 + (caption is not None):
                if isinstance(m := media(name), StickerPayload) and caption is not None:
                    return error('A sticker takes no `text`.')
                sent = await deliver(args, m, caption)
            case {'message_id': int(id)} if len(args) == 1 and history is not None:
                match await history.payload(id):
                    case Dice(emoji=emoji):
                        sent = await dice(args, emoji)
                    case m:
                        sent = await deliver(args, m, None)
            case {'message_id': int()} if len(args) == 1:
                return error('This chat has no history to read.')
            case {'sticker': str(address)} if len(args) == 1:
                sent = await deliver(args, await packs.sticker(address), None)
            case {'dice': str(emoji)} if len(args) == 1:
                if emoji not in DiceEmoji:
                    return error(f'Telegram rolls only these emoji: {" ".join(DiceEmoji)}')
                sent = await dice(args, emoji)
            case {'markdown': str(markdown)} if len(args) == 1:
                sent = await rich(args, markdown)
            case {'widget': {'path': str(name)} as w} if (
                len(args) == 1 + (caption is not None) and widget is not None
            ):
                html = host_file(cwd, name, who, allowed=allowed()).read_text(encoding='utf-8')
                on_request = (
                    None
                    if (e := w.get('on_request')) is None
                    else executable(cwd, e, who, allowed=allowed())
                )
                sent = await widget(args, html, w.get('data'), caption, on_request)
            case _:
                return error(f'Give one of {forms}.')
        log.info('send: %d: %s', chat_id, args)
        # Only an edit of an inline message, which the Bot API answers with no
        # message, leaves none to describe.
        if sent is None:
            return {'content': [{'type': 'text', 'text': 'Edited into the inline message.'}]}
        # The sender, the text and the media let a later prompt refer to the
        # message by its id, and `rich` only marks the rich form, which the
        # markdown of the call holds.
        fields = describe(sent, sent.caption or '', await packs_of((sent,)))
        if 'rich' in fields:
            fields['rich'] = True
        return {'content': [{'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}]}

    return send


_AGENT_REACTION = (
    ' A reaction to a message of another agent starts a turn of that agent, and in a '
    'turn without a message of the owner it takes one of `turns_left`.'
)


def react_tool(
    chat_id: int, react: Callable[[int | None, str | None], Awaitable[None]], *, agents: bool
) -> SdkMcpTool[ReactArgs]:
    @tool(
        'react',
        'React to a message of the chat by its `message_id`, or to the message of the turn '
        'without it, with an `emoji`, or take your reaction away without one.'
        + (_AGENT_REACTION if agents else ''),
        ReactArgs,
    )
    async def react_(args: ReactArgs) -> ToolResult:
        if (emoji := args.get('emoji')) is not None and emoji not in ReactionEmoji:
            return error(f'Telegram takes only these emoji: {" ".join(ReactionEmoji)}')
        await react(args.get('message_id'), emoji)
        log.info('react: %d: %s', chat_id, args)
        return {'content': [{'type': 'text', 'text': 'Done.'}]}

    return react_
