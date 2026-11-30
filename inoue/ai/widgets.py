import asyncio

from typing import TYPE_CHECKING, TypedDict, cast

from claude_agent_sdk import tool
from telegram import Message
from telegram.error import TelegramError

from bot import answer_widget_query, edit_widget_data
from inoue.db import db
from inoue.env import USER_ID
from inoue.log import log

from . import notify, shell
from .agents import agent_of
from .chat_tools import AgentKey, Ref
from .history import record, recorded, recorded_at, sees, thread

if TYPE_CHECKING:
    from claude_agent_sdk import SdkMcpTool

    from .chat_tools import ToolResult

# Telegram fails a request unanswered for 15 seconds, and
# each request waits for the ones before it.
ON_REQUEST_SECS = 2

# Each request reads the chat data of the edit before it.
_lock = asyncio.Lock()


class EditArgs(TypedDict):
    message_id: int
    data: str


def edit_tool(agent: AgentKey) -> SdkMcpTool[EditArgs]:
    '''The edit tool of `agent`.'''

    @tool(
        'edit',
        'Edit the `data` of a widget by its `message_id`, which an empty text clears.',
        EditArgs,
    )
    async def edit(args: EditArgs) -> ToolResult:
        message_id, data = Ref(args['message_id']), args['data']
        async with _lock:
            if (
                (m := recorded(message_id)) is None
                or not sees(agent, m)
                or 'widget' not in m.api_kwargs
            ):
                raise ValueError(f'Message {message_id} is no widget of this chat.')
            # Telegram refuses an edit that changes nothing.
            if data == m.api_kwargs['widget'].get('chat_data', ''):
                raise ValueError('The widget already has this data.')
            await _write(m, data)
        log.info('edit: %s', args)
        return {'content': [{'type': 'text', 'text': 'Done.'}]}

    return edit


async def answer(query: object, tools: notify.Tools) -> tuple[Ref, dict[notify.Agent, str]]:
    '''Answers a request of `USER_ID` to a widget of an agent through
    its `on_request` from the send tool, which calls `tools`, and returns the
    id of the widget's message with the `notify` texts of `on_request` as
    `notify.texts` gives them.'''
    match query:
        case {
            'id': str(id),
            'from': {'id': int(sender)} as user,
            'chat': {'id': int(chat_id)},
            'message_id': int(telegram_id),
            'data': str(request),
        } if (
            sender == USER_ID
            and (on_request := db.ai_widget(chat_id, telegram_id)) is not None
            # The record of a message keeps the `AiWidget` row of its widget.
            and (found := recorded_at(chat_id, telegram_id)) is not None
        ):
            message_id = found[0]
            by = notify.Person.of(user)
        case _:
            raise ValueError(f'Unknown widget query: {query}')
    notify.admit(message_id, by)
    async with _lock:
        try:
            result, woken = await _run(message_id, on_request, request, by, tools)
            await answer_widget_query(id, result)
        except (ValueError, TelegramError) as e:
            log.warning('widget: %d: %s: %s', message_id, type(e).__name__, e)
            # A widget waits 15 seconds for an unanswered request to fail.
            await answer_widget_query(id, None)
            return message_id, {}
    return message_id, woken


async def request(
    message_id: Ref, text: str, by: notify.Agent, tools: notify.Tools
) -> dict[notify.Agent, str]:
    '''Sends the request `text` of the agent `by` to the `on_request` of the
    widget of a message, which calls `tools` and whose `data` becomes the chat
    data, and returns the `notify` texts for the other agents.'''
    notify.admit(message_id, by)
    async with _lock:
        if (m := recorded(message_id)) is None or (
            on_request := db.ai_widget(m.chat_id, m.message_id)
        ) is None:
            raise ValueError('This widget takes no requests.')
        _, woken = await _run(message_id, on_request, text, by, tools)
    return notify.started(message_id, woken, by)


async def _run(
    message_id: Ref, on_request: str, request: str, by: notify.Requester, tools: notify.Tools
) -> tuple[str | None, dict[notify.Agent, str]]:
    '''The `result` and the `notify` texts of `on_request` for `request` of
    `by`, whose `data` becomes the chat data.'''
    m = recorded(message_id)
    # The record of a message keeps the `AiWidget` row of its widget.
    assert m is not None
    owner = agent_of(m.chat_id, thread(m))
    # A widget lies in the topic of the agent that sent it.
    assert owner is not None
    data: str | None = m.api_kwargs['widget'].get('chat_data')
    stdin = {'request': request, 'data': data, **notify.requester(by)}
    raw = dict(await shell.ask(on_request, stdin, ON_REQUEST_SECS, tools(owner)))
    woken = notify.texts(raw.pop('notify', None), owner)
    if not (raw.keys() <= {'data', 'result'} and all(isinstance(v, str) for v in raw.values())):
        raise ValueError(f'Invalid output: {raw}')
    output = cast('dict[str, str]', raw)
    if (new := output.get('data')) is not None and new != (data or ''):
        await _write(m, new)
    return output.get('result'), woken


async def _write(m: Message, data: str) -> Message:
    '''Replaces the chat data of the widget of `m` with `data`, or clears it
    with an empty `data`, and returns the recorded message.'''
    await edit_widget_data(m.chat_id, m.message_id, data)
    fields = m.to_dict()
    widget = {k: v for k, v in m.api_kwargs['widget'].items() if k != 'chat_data'}
    fields['widget'] = {**widget, 'chat_data': data} if data else widget
    record(edited := Message.de_json(fields, None))
    return edited
