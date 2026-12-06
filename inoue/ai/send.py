import json
import mimetypes

from dataclasses import dataclass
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

from . import packs, shell
from .chat_tools import AgentKey, Ref, ToolResult, error
from .history import ref
from .tool_socket import COMMAND, DOCS

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from pathlib import Path

    from claude_agent_sdk import SdkMcpTool
    from telegram import Message

    from .chat_tools import Fields, History
    from .known import Known


class ReactArgs(TypedDict):
    message_id: NotRequired[int]
    emoji: NotRequired[str]


class SendArgs(TypedDict):
    path: NotRequired[str]
    message_id: NotRequired[int]
    sticker: NotRequired[str]
    dice: NotRequired[str]
    text: NotRequired[str]


class WidgetArgs(TypedDict):
    path: str
    data: NotRequired[str]
    on_request: NotRequired[str]


class AgentSendArgs(SendArgs):
    to: NotRequired[str]
    widget: NotRequired[WidgetArgs]


# Sends the media of a send call with its caption.
type Deliver = Callable[[Mapping[str, object], MediaPayload, str | None], Awaitable[Message | None]]
# Sends the dice of a send call by its emoji.
type DiceSender = Callable[[Mapping[str, object], str], Awaitable[Message | None]]
# Sends the widget of a send call with its HTML, its chat data, its caption and
# its `on_request`.
type WidgetSender = Callable[
    [Mapping[str, object], str, str | None, str | None, str | None], Awaitable[Message | None]
]
# Sends the media of a send call with its caption, its dice, or its text alone to
# the agent or the channel of its `to`, and returns the message that the bot
# posted, which an agent of another bot lacks.
type Forward = Callable[
    [Mapping[str, object], str, MediaPayload | DiceEmoji | None, str | None],
    Awaitable[Message | None],
]


@dataclass(frozen=True, slots=True)
class AgentSends:
    '''An agent, and what only an agent sends: a widget, and a message to
    another agent.'''

    agent: AgentKey
    widget: WidgetSender
    forward: Forward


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


def send_tool(
    cwd: str,
    chat_id: int,
    history: History | None,
    allowed: Callable[[], bool],
    *,
    deliver: Deliver,
    dice: DiceSender,
    agent: AgentSends | None,
    known: Callable[[], Awaitable[Known]],
) -> SdkMcpTool[AgentSendArgs]:
    '''The send tool, which also sends what `agent` sends unless it is None.'''
    who = f'send: {chat_id}'
    reader = None if agent is None else agent.agent

    def media(name: str) -> MediaPayload:
        path = shell.host_file(cwd, name, who, allowed=allowed())
        if (size := path.stat().st_size) > UPLOAD_LIMIT:
            raise ValueError(f'The file has {size} bytes, over the limit of {UPLOAD_LIMIT}.')
        return payload(path)

    description = (
        'Send one of these to the chat: a file on the host by its `path`; the media of a message '
        'by its `message_id`; a sticker that the stickers tool shows, as `<pack>/<number>`; or a '
        '`dice` that Telegram rolls, by its emoji. A WebP file is sent as a sticker. A `path` '
        'other than a WebP file takes an optional `text` '
        f'beside it as its caption, of at most {MessageLimit.CAPTION_LENGTH} characters.'
    )
    forms = '`path`, `message_id`, `sticker` and `dice`'
    if agent is not None:
        # `docs.py` prints `widget.md` beside this file.
        description += (
            ' Or send a widget embedded inside the message, by `widget`: the HTML file at '
            '`path` with the optional `data` and `on_request`, and an optional `text` beside '
            f'`widget` as its caption. `{COMMAND} {DOCS} widget` in a shell command prints '
            'the guide to writing one. '
            'With `to`, send to another agent or to a channel instead of this chat, by its id, '
            'where `text` can also be sent alone, and `widget` is unsupported. What you write in '
            'a turn reaches only your own chat, so a reply to another agent or in a channel is '
            'also sent with `to`. In an unattended turn, each send with `to` takes one of '
            '`turns_left`.'
        )
        forms = '`path`, `message_id`, `sticker`, `dice` and `widget`'

    @tool('send', description, SendArgs if agent is None else AgentSendArgs)
    async def send(args: AgentSendArgs) -> ToolResult:
        caption = args.get('text')
        to = args.get('to')
        # The number of the forms of `forms` that the call gives.
        given = len(args) - (caption is not None) - (to is not None)
        limit = MessageLimit.CAPTION_LENGTH if given else MessageLimit.MAX_TEXT_LENGTH
        if caption is not None and (n := len(caption)) > limit:
            return error(f'The `text` has {n} characters, over the limit of {limit}.')

        async def out(m: MediaPayload, caption: str | None) -> Message | None:
            if to is None:
                return await deliver(args, m, caption)
            assert agent is not None
            return await agent.forward(args, to, m, caption)

        async def roll(emoji: str) -> Message | None:
            if to is None:
                return await dice(args, emoji)
            assert agent is not None
            return await agent.forward(args, to, DiceEmoji(emoji), None)

        noted: Fields = {}
        match args:
            case {'text': str(text)} if not given and to is not None and agent is not None:
                if not text.strip():
                    return error('`text` is empty.')
                sent = await agent.forward(args, to, None, text)
            case {'path': str(name)} if given == 1:
                if isinstance(m := media(name), StickerPayload) and caption is not None:
                    return error('A sticker takes no `text`.')
                sent = await out(m, caption)
            case {'message_id': int(id)} if given == 1 and caption is None and history is not None:
                match await history.payload(Ref(id)):
                    case Dice(emoji=emoji):
                        sent = await roll(emoji)
                    case m:
                        sent = await out(m, None)
            case {'message_id': int()} if given == 1 and caption is None:
                return error('This chat has no history to read.')
            case {'sticker': str(address)} if given == 1 and caption is None:
                s = await packs.sticker(address)
                sent = await out(s, None)
                noted = await packs.unheld_note(address, s.content, reader, known)
            case {'dice': str(emoji)} if given == 1 and caption is None:
                if emoji not in DiceEmoji:
                    return error(f'Telegram rolls only these emoji: {" ".join(DiceEmoji)}')
                sent = await roll(emoji)
            case {'widget': {'path': str(name)} as w} if (
                given == 1 and to is None and agent is not None
            ):
                html = shell.host_file(cwd, name, who, allowed=allowed()).read_text(
                    encoding='utf-8'
                )
                on_request = (
                    None
                    if (e := w.get('on_request')) is None
                    else shell.executable(cwd, e, who, allowed=allowed())
                )
                sent = await agent.widget(args, html, w.get('data'), caption, on_request)
            case _ if to is not None:
                return error(
                    'With `to`, give `text` alone or one of `path`, `message_id`, `sticker` and '
                    '`dice`.'
                )
            case _:
                return error(f'Give one of {forms}.')
        log.info('send: %d: %s', chat_id, args)
        # Only an edit of an inline message, which the Bot API answers with no
        # message, and a text for an agent of another bot leave no message.
        if sent is None:
            done = 'Edited into the inline message.' if to is None else f'Sent to {to}.'
            return {'content': [{'type': 'text', 'text': done}]}
        # The call holds the rest of the message, so Claude lacks only the id
        # that a later prompt refers to it by, the value that Telegram rolled
        # and a note on the sticker that its context lacks, such as after a
        # compaction.
        fields: Fields = {} if (id := ref(sent)) is None else {'id': id}
        if (d := sent.dice) is not None:
            fields['dice'] = d.to_dict()
        fields |= noted
        return {'content': [{'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}]}

    return send


_AGENT_REACTION = (
    ' A reaction to a message of another agent starts a turn of that agent, and in an '
    'unattended turn it takes one of `turns_left`.'
)


def react_tool(
    chat_id: int, react: Callable[[Ref | None, str | None], Awaitable[None]], *, agents: bool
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
        await react(None if (id := args.get('message_id')) is None else Ref(id), emoji)
        log.info('react: %d: %s', chat_id, args)
        return {'content': [{'type': 'text', 'text': 'Done.'}]}

    return react_
