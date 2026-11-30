import unicodedata

from typing import TYPE_CHECKING

from telegram.error import BadRequest

from bot import RICH_BYTES, MessageArg, Responder, command, send_rich, sent_blocks

from .ctx import get_context
from .env import MEDIA_STAGING_CHAT_ID, MEDIA_STAGING_MESSAGE_THREAD_ID
from .gather import Gathering
from .merge import Key, session_key

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from telegram import Message

# Telegram for Android and Telegram Desktop send a text too long for one message
# as several, each but the last of at least 2048 UTF-16 units, which take at
# least 1024 code points. They cut at a blank line where they can, and trim the
# whitespace around each cut.
CUT_LENGTH = 1024
SEPARATOR = '\n\n'

# A phone shows about this many lines of this many columns on a screen.
SCREEN_LINES = 30
SCREEN_COLUMNS = 40

_parts = Gathering()


def _rows(line: str) -> int:
    width = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in line)
    return 1 + width // SCREEN_COLUMNS


def _is_long(markdown: str) -> bool:
    '''Whether `markdown` takes more than a screen of a phone.'''
    return sum(map(_rows, markdown.splitlines())) > SCREEN_LINES


async def _send(rs: Responder, markdown: str):
    if not rs.takes_rich():
        return await rs.reply_cached('This reply cannot be a rich message.')
    if (size := len(markdown.encode())) > RICH_BYTES:
        return await rs.reply_cached(
            f'The markdown takes {size} bytes, and a rich message holds {RICH_BYTES}.'
        )
    try:
        if not (_is_long(markdown) and rs.takes_rich_blocks()):
            return await rs.reply_rich(markdown)
        # Markdown is parsed inside no quotation, so the staging chat turns it
        # into the blocks that a quotation holds.
        staged = await send_rich(
            MEDIA_STAGING_CHAT_ID,
            markdown,
            message_thread_id=MEDIA_STAGING_MESSAGE_THREAD_ID,
            reply_to=None,
            disable_notification=get_context().sender_is_host(),
        )
        await rs.reply_rich_blocks(
            [{'type': 'expandable_blockquote', 'blocks': sent_blocks(staged)}]
        )
    except BadRequest as e:
        await rs.reply_cached(f'Telegram refused the markdown: {e.message}')


async def _gather(rs: Responder, msg: Message, key: Key, text: str):
    if (arrivals := await _parts.add(key, rs, msg, text)) is not None:
        await _send(arrivals[0][0], SEPARATOR.join(part for _, _, part in arrivals))


def take(rs: Responder, msg: Message) -> Coroutine | None:
    '''Gathers `msg` when it continues a text that a call of /md waits for.'''
    if (
        msg.text is not None
        and msg.edit_date is None
        and (key := session_key(msg)) is not None
        and key in _parts
    ):
        return _gather(rs, msg, key, msg.text)


@command(public=True)
async def handle_md(rs: Responder, arg: MessageArg):
    '''Sends the text as a rich message of markdown'''
    if not arg:
        return await rs.reply_cached('Usage: /md <markdown>')
    if (
        len(rs.get_text()) < CUT_LENGTH
        or (msg := rs.get_message()) is None
        or (key := session_key(msg)) is None
    ):
        return await _send(rs, arg)
    await _gather(rs, msg, key, arg)
