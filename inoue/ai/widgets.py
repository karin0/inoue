import asyncio

from typing import TYPE_CHECKING, TypedDict, cast

from claude_agent_sdk import tool
from telegram import Message
from telegram.error import TelegramError

from bot import answer_widget_query, edit_widget_data
from inoue.db import db
from inoue.env import USER_ID
from inoue.log import log

from . import shell
from .history import record, recorded

if TYPE_CHECKING:
    from claude_agent_sdk import SdkMcpTool

    from .chat_tools import ToolResult

# Telegram fails a request unanswered for 15 seconds, and
# each request waits for the ones before it.
ON_REQUEST_SECS = 2
OUTPUT_FIELDS = frozenset(('data', 'result', 'notify'))

# Each request reads the chat data of the edit before it.
_lock = asyncio.Lock()


class EditArgs(TypedDict):
    message_id: int
    data: str


def edit_tool() -> SdkMcpTool[EditArgs]:
    @tool(
        'edit',
        'Edit the `data` of a widget by its `message_id`, which an empty text clears.',
        EditArgs,
    )
    async def edit(args: EditArgs) -> ToolResult:
        message_id, data = args['message_id'], args['data']
        async with _lock:
            if (m := recorded(message_id)) is None or 'widget' not in m.api_kwargs:
                raise ValueError(f'Message {message_id} is no widget of this chat.')
            # Telegram refuses an edit that changes nothing.
            if data == m.api_kwargs['widget'].get('chat_data', ''):
                raise ValueError('The widget already has this data.')
            await _write(m, data)
        log.info('edit: %s', args)
        return {'content': [{'type': 'text', 'text': 'Done.'}]}

    return edit


async def answer(query: object) -> tuple[Message, str] | None:
    '''Answers a request of a widget of the private chat of `USER_ID` through
    its `on_request` from the send tool, and returns the widget's message with
    the `notify` text of `on_request`.'''
    match query:
        case {
            'id': str(id),
            'from': {'id': int(sender)},
            'chat': {'id': int(chat_id)},
            'message_id': int(message_id),
            'data': str(request),
        } if (
            sender == chat_id == USER_ID
            and (on_request := db.ai_widget(USER_ID, message_id)) is not None
        ):
            pass
        case _:
            raise ValueError(f'Unknown widget query: {query}')
    async with _lock:
        try:
            m, output = await _run(message_id, on_request, request)
            await answer_widget_query(id, output.get('result'))
        except (ValueError, TelegramError) as e:
            log.warning('widget: %d: %s: %s', message_id, type(e).__name__, e)
            # A widget waits 15 seconds for an unanswered request to fail.
            await answer_widget_query(id, None)
            return None
    return None if (text := output.get('notify')) is None else (m, text)


async def request(message_id: int, text: str) -> str | None:
    '''The `result` of the `on_request` of the widget of a message for the
    request `text` of its agent, whose `data` becomes the chat data.'''
    async with _lock:
        if (on_request := db.ai_widget(USER_ID, message_id)) is None:
            raise ValueError('This widget takes no requests.')
        _, output = await _run(message_id, on_request, text)
    return output.get('result')


async def _run(message_id: int, on_request: str, request: str) -> tuple[Message, dict[str, str]]:
    '''The widget's message and the output of `on_request` for `request`, whose
    `data` becomes the chat data.'''
    m = recorded(message_id)
    # The record of a message keeps the `AiWidget` row of its widget.
    assert m is not None
    data: str | None = m.api_kwargs['widget'].get('chat_data')
    raw = await shell.ask(on_request, {'request': request, 'data': data}, ON_REQUEST_SECS)
    if not (raw.keys() <= OUTPUT_FIELDS and all(isinstance(v, str) for v in raw.values())):
        raise ValueError(f'Invalid output: {raw}')
    output = cast('dict[str, str]', raw)
    if (new := output.get('data')) is not None and new != (data or ''):
        m = await _write(m, new)
    return m, output


async def _write(m: Message, data: str) -> Message:
    '''Replaces the chat data of the widget of `m` with `data`, or clears it
    with an empty `data`, and returns the recorded message.'''
    await edit_widget_data(m.chat_id, m.message_id, data)
    fields = m.to_dict()
    widget = {k: v for k, v in m.api_kwargs['widget'].items() if k != 'chat_data'}
    fields['widget'] = {**widget, 'chat_data': data} if data else widget
    record(edited := Message.de_json(fields, None))
    return edited
