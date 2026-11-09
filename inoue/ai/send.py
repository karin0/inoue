import json
import mimetypes

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool
from telegram.constants import ReactionEmoji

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
    deliver: Callable[[Mapping[str, object], MediaPayload], Awaitable[Message | None]],
    rich: Callable[[Mapping[str, object], str], Awaitable[Message | None]],
) -> SdkMcpTool[SendArgs]:
    root = Path(cwd).resolve()

    def file(name: str) -> MediaPayload:
        path = Path(cwd, Path(name).expanduser())
        if not (allowed() or path.resolve().is_relative_to(root)):
            log.warning('send: %d: refused: %s', chat_id, path)
            raise ValueError('This turn sends only a file in your working directory.')
        if not path.is_file():
            raise ValueError(f'No file at {tilde(path)}.')
        if (size := path.stat().st_size) > UPLOAD_LIMIT:
            raise ValueError(f'The file has {size} bytes, over the limit of {UPLOAD_LIMIT}.')
        return payload(path)

    @tool(
        'send',
        'Send one of these to the chat: a file on the host by its `path`, absolute or relative '
        'to your working directory; the media of a message by its `message_id`; a sticker that '
        'the stickers tool shows, as `<pack>/<number>`; or a rich message in `markdown`, which '
        'Telegram shows formatted. A WebP file is sent as a sticker. Telegram reads GitHub '
        'Flavored Markdown with `||spoiler||`, `==marked text==` and `$formula$`, so escape a '
        'literal dollar sign as `\\$`.',
        SendArgs,
    )
    async def send(args: SendArgs) -> ToolResult:
        match args:
            case {'path': str(name)} if len(args) == 1:
                sent = await deliver(args, file(name))
            case {'message_id': int(id)} if len(args) == 1 and history is not None:
                sent = await deliver(args, await history.payload(id))
            case {'message_id': int()} if len(args) == 1:
                return error('This chat has no history to read.')
            case {'sticker': str(address)} if len(args) == 1:
                sent = await deliver(args, await packs.sticker(address))
            case {'markdown': str(markdown)} if len(args) == 1:
                sent = await rich(args, markdown)
            case _:
                return error('Give one of `path`, `message_id`, `sticker` and `markdown`.')
        log.info('send: %d: %s', chat_id, args)
        # Only an edit of an inline message, which the Bot API answers with no
        # message, leaves none to describe.
        if sent is None:
            return {'content': [{'type': 'text', 'text': 'Edited into the inline message.'}]}
        # The sender, the text and the media let a later prompt refer to the
        # message by its id, and `rich` only marks the rich form, which the
        # markdown of the call holds.
        fields = describe(sent, '', await packs_of((sent,)))
        if 'rich' in fields:
            fields['rich'] = True
        return {'content': [{'type': 'text', 'text': json.dumps(fields, ensure_ascii=False)}]}

    return send


_AGENT_REACTION = (
    ' A reaction to a message of another agent starts a turn of that agent, and in a '
    'turn without a message of your owner it takes one of `turns_left`.'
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
