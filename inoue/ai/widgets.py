import asyncio
import json
import os
import shlex

from telegram import Message
from telegram.error import TelegramError

from bot import answer_widget_query, edit_widget_data
from inoue.db import db
from inoue.env import AI_ENV, USER_ID
from inoue.log import log

from . import shell
from .history import record, recorded, thread
from .session import pass_notify

# Telegram fails a request unanswered for 15 seconds, and
# each request waits for the ones before it.
ON_REQUEST_SECS = 2
OUTPUT_FIELDS = frozenset(('data', 'result', 'notify'))

# Each request reads the chat data that the one before it wrote.
_lock = asyncio.Lock()


async def handle_widget_query(query: object):
    '''Answers a request of a widget of the private chat of `USER_ID` through
    the `on_request` that the send tool keeps for it, and passes its `notify`
    to the agent of its topic.'''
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
        m = recorded(message_id)
        # The record of a message keeps the `AiWidget` row of its widget.
        assert m is not None
        data: str | None = m.api_kwargs['widget'].get('chat_data')
        try:
            output = await _call(on_request, request, data)
            if (new := output.get('data')) is not None and new != (data or ''):
                await edit_widget_data(USER_ID, message_id, new)
                _record_data(m, new)
            await answer_widget_query(id, output.get('result'))
        except (ValueError, TelegramError) as e:
            log.warning('widget: %d: %s: %s', message_id, type(e).__name__, e)
            # A widget waits 15 seconds for an unanswered request to fail.
            await answer_widget_query(id, None)
            return
    if (text := output.get('notify')) is not None:
        pass_notify(thread(m), message_id, text)


async def _call(on_request: str, request: str, data: str | None) -> dict[str, str]:
    stdin = json.dumps({'request': request, 'data': data}, ensure_ascii=False).encode()
    code, out, err = await shell.call(
        shlex.quote(on_request),
        stdin,
        ON_REQUEST_SECS,
        os.path.dirname(on_request),
        {**os.environ, **AI_ENV},
    )
    if code != 0:
        raise ValueError(f'{shell.status(code)}\n{err}')
    match json.loads(out):
        case dict() as output if output.keys() <= OUTPUT_FIELDS and all(
            isinstance(v, str) for v in output.values()
        ):
            return output
    raise ValueError(f'Invalid output: {out}')


def _record_data(m: Message, data: str):
    '''Records `data` as the chat data of the widget of `m`, which an empty
    `data` clears.'''
    fields = m.to_dict()
    widget = {k: v for k, v in m.api_kwargs['widget'].items() if k != 'chat_data'}
    fields['widget'] = {**widget, 'chat_data': data} if data else widget
    record(Message.de_json(fields, None))
