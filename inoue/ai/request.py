import json

from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool

from inoue.log import log

from . import pages, widgets
from .chat_tools import ToolResult, error
from .history import link, recorded
from .pages import Source

if TYPE_CHECKING:
    from collections.abc import Callable

    from claude_agent_sdk import SdkMcpTool


class RequestArgs(TypedDict):
    # The schema of claude-agent-sdk takes a JSON value other than null as
    # this union.
    request: str | int | float | bool | list | dict
    message_id: NotRequired[int]


def _target(message_id: int, thread_id: int) -> Source | int | None:
    '''The widget of a message, or the page that the message links for the
    agent of the topic.'''
    if (m := recorded(message_id)) is None:
        return None
    if 'widget' in m.api_kwargs:
        return message_id
    return None if (url := link(m)) is None else pages.source(url, thread_id)


def request_tool(
    thread_id: int, source: Callable[[], Source | int | None]
) -> SdkMcpTool[RequestArgs]:
    '''The request tool of the agent of a topic, where `source` gives the page
    or the message of the widget that started the turn.'''

    @tool(
        'request',
        'Send `request` to the `on_request` of the widget or the linked page in the message '
        '`message_id`, and return the `result` that it prints. Without `message_id`, the '
        'request goes to the widget or the page whose `notify` started the turn. `request` '
        'is a string for a widget, or a JSON value for a page.',
        RequestArgs,
    )
    async def request(args: RequestArgs) -> ToolResult:
        if (message_id := args.get('message_id')) is None:
            if (target := source()) is None:
                return error('No page or widget started this turn, so give a `message_id`.')
        elif (target := _target(message_id, thread_id)) is None:
            return error(f'Message {message_id} has no widget and links no page of yours.')
        match target, args['request']:
            case int(widget), str(text):
                result = await widgets.request(widget, text)
            case int(), _:
                return error('The `request` of a widget is a string.')
            case Source() as page, query:
                result = await page.request(query)
        log.info('request: %s', args)
        return {'content': [{'type': 'text', 'text': json.dumps(result, ensure_ascii=False)}]}

    return request
