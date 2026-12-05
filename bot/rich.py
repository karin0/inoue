import warnings

from typing import TYPE_CHECKING

from pyromark import Options, events_with_range
from telegram import InlineKeyboardMarkup, InputMessageContent, Message, ReplyParameters
from telegram.warnings import PTBUserWarning

from .app import bot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyromark.event import Event

# Telegram keeps about this many bytes of the markdown of a rich message, and
# drops the rest without an error.
RICH_BYTES = 35000

_TEXTS = ('summary', 'text', 'expression', 'alternative_text', 'button', 'credit', 'caption')
_BLOCKS = ('blocks', 'items', 'buttons')


def rich_text(rich: object) -> str:
    '''The text of `rich`, a rich message or a part of one as the Bot API
    returns it, without its formatting and with a line for each block.'''
    match rich:
        case str():
            return rich
        case list() | tuple():
            return ''.join(map(rich_text, rich))
        case dict():
            text = ''.join(rich_text(rich[k]) for k in _TEXTS if k in rich)
            lines = [rich_text(x) for k in _BLOCKS for x in rich.get(k, ())]
            rows = [' '.join(map(rich_text, row)) for row in rich.get('cells', ())]
            return '\n'.join([*([text] if text else ()), *lines, *rows])
        case _:
            return ''


# The blocks of a rich message, as the Bot API takes and returns them.
type RichBlocks = Sequence[Mapping[str, object]]


_OPTIONS = Options.ENABLE_TABLES | Options.ENABLE_STRIKETHROUGH | Options.ENABLE_TASKLISTS


def _starts_line(event: Event | None) -> bool:
    match event:
        case 'SoftBreak' | 'HardBreak' | {'Start': 'Paragraph' | 'Item' | 'TableCell'}:
            return True
        case _:
            return False


def _for_telegram(markdown: str) -> str:
    '''`markdown` changed where Telegram reads it differently from GFM. GFM lets
    a table interrupt a paragraph, but Telegram joins the table to the
    paragraph as text, so a blank line goes before each table right below a
    line that is not blank. Telegram opens a heading at a `#` that starts a
    line even without a space after it, so such a `#` in text is escaped.'''
    source = markdown.encode()
    inserts: list[tuple[int, bytes]] = []
    last = None
    for event, span in events_with_range(markdown, options=_OPTIONS):
        match event:
            case {'Start': {'Table': _}}:
                line = source.rfind(b'\n', 0, span['start']) + 1
                prefix = source[line : span['start']]
                above = source[source.rfind(b'\n', 0, line - 1) + 1 : line - 1]
                # A table on the line of a list marker starts its item.
                if line and above.strip(b' \t>') and not prefix.strip(b' \t>'):
                    # The blank line keeps the `>` of the quotations that hold the table.
                    inserts.append((line, prefix.rstrip() + b'\n'))
            case {'Text': _} if (
                _starts_line(last)
                and source.startswith(b'#', span['start'])
                and not source.endswith(b'\\', 0, span['start'])
            ):
                inserts.append((span['start'], b'\\'))
        last = event
    pieces: list[bytes] = []
    copied = 0
    for at, text in inserts:
        pieces += (source[copied:at], text)
        copied = at
    pieces.append(source[copied:])
    return b''.join(pieces).decode()


def _body(content: str | RichBlocks, html: bool) -> dict[str, object]:
    if isinstance(content, str):
        return {'html': content} if html else {'markdown': _for_telegram(content)}
    return {'blocks': content}


def sent_blocks(message: Message) -> RichBlocks:
    '''The blocks of `message`, a rich message that the bot sent.'''
    # python-telegram-bot lacks `rich_message` of Bot API 10.1.
    return message.api_kwargs['rich_message']['blocks']


def rich_content(content: str | RichBlocks) -> InputMessageContent:
    '''The content of an inline result that is a rich message of `content`,
    which is markdown or blocks.'''
    # python-telegram-bot lacks `InputRichMessageContent` of Bot API 10.1.
    return InputMessageContent(api_kwargs={'rich_message': _body(content, html=False)})


async def send_rich(
    chat_id: int,
    content: str | RichBlocks,
    *,
    html: bool = False,
    message_thread_id: int | None,
    reply_to: int | None,
    disable_notification: bool | None = None,
) -> Message:
    '''Sends a rich message of `content`, which is markdown, or HTML when `html`
    holds, or blocks, in reply to the message `reply_to`.'''
    # python-telegram-bot lacks `sendRichMessage` of Bot API 10.1.
    return await bot.do_api_request(
        'sendRichMessage',
        {
            'chat_id': chat_id,
            'message_thread_id': message_thread_id,
            'disable_notification': disable_notification,
            'rich_message': _body(content, html),
            'reply_parameters': None
            if reply_to is None
            else ReplyParameters(reply_to, allow_sending_without_reply=True),
        },
        Message,
    )


# PTB warns that `Bot.edit_message_text` covers each call of `editMessageText`
# through `do_api_request`, which `edit_rich` makes for `rich_message`.
warnings.filterwarnings('ignore', r"Please use 'Bot\.editMessageText'", PTBUserWarning)


async def edit_rich(
    chat_id: int | None,
    message_id: int | None,
    inline_message_id: str | None,
    content: str | RichBlocks,
    *,
    html: bool,
    reply_markup: InlineKeyboardMarkup | None = None,
):
    '''Replaces the content of a message with a rich message of `content`,
    which is markdown, or HTML when `html` holds, or blocks, and its buttons
    with those of `reply_markup`.'''
    # python-telegram-bot lacks `rich_message` of Bot API 10.1.
    await bot.do_api_request(
        'editMessageText',
        {
            'chat_id': chat_id,
            'message_id': message_id,
            'inline_message_id': inline_message_id,
            'rich_message': _body(content, html),
            'reply_markup': reply_markup,
        },
    )
