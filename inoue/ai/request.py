from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool

from bot import create_task
from inoue.log import log

from . import pages, remote, widgets
from .agents import agent_id
from .chat_tools import Ref, ToolResult, error
from .history import link, recorded, sees
from .pages import Source
from .remote import Wake

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from claude_agent_sdk import SdkMcpTool
    from telegram import Message

    from .notify import Agent, Tools

# Runs a turn of an agent about a `notify` text that the `on_request` of a
# page or of the widget of a message returned, and returns whether it ended
# without an error.
type Turn = Callable[[Agent, str, Source | Ref], Coroutine[object, object, bool]]


class RequestArgs(TypedDict):
    # The schema of claude-agent-sdk takes a JSON value other than null as
    # this union.
    request: str | int | float | bool | list | dict
    message_id: NotRequired[int]


def _target(message_id: Ref, m: Message, thread_id: int) -> Source | Ref | None:
    '''The page that the message `m`, whose id is `message_id`, links for the
    agent of the topic, or the widget of the message.'''
    if 'widget' in m.api_kwargs:
        return message_id
    return None if (url := link(m)) is None else pages.source(url, thread_id)


async def send(target: Source | Ref, query: object, by: Agent, turn: Turn, tools: Tools):
    '''Sends the request `query` of the agent `by` to the `on_request` of the
    page or of the widget of the message `target`, which calls `tools`, and
    runs `turn` about each `notify` text for another agent.'''
    match target, query:
        case int(), str():
            woken = await widgets.request(Ref(target), query, by, tools)
        case int(), _:
            raise ValueError('The `request` of a widget is a string.')
        case Source(), _:
            woken = await target.request(query, by, tools)
            # The request of `by` ended the wait of the page.
            target = replace(target, wait=False)
    for agent, notify in woken.items():
        create_task(turn(agent, notify, target))


def request_tool(
    thread_id: int, source: Callable[[], Source | Wake | Ref | None], turn: Turn, tools: Tools
) -> SdkMcpTool[RequestArgs]:
    '''The request tool of the agent of a topic, where `source` gives the page,
    the message of the widget or the message of another bot that started the
    turn, and `turn` and `tools` are those of `send`.'''

    @tool(
        'request',
        'Send `request` to the `on_request` of the linked page or the widget in the message '
        '`message_id`. Without `message_id`, the request goes to the page or the widget whose '
        '`notify` started the turn. `request` is a JSON value for a page, or a string for a '
        'widget.',
        RequestArgs,
    )
    async def request(args: RequestArgs) -> ToolResult:
        # The widget that started the turn may lie in the topic of another agent.
        if (message_id := args.get('message_id')) is None or message_id == source():
            if (target := source()) is None:
                return error('No page or widget started this turn, so give a `message_id`.')
        elif (m := recorded(Ref(message_id))) is None or not sees(thread_id, m):
            return error(f'No message {message_id}.')
        elif (target := _target(Ref(message_id), m, thread_id)) is None:
            return error(f'Message {message_id} links no page and has no widget.')
        if isinstance(target, Wake):
            await remote.call(
                target.by.bot,
                'request',
                {'request': args['request']},
                by=agent_id(thread_id),
                reply_to=target.message_id,
            )
        else:
            await send(target, args['request'], thread_id, turn, tools)
        log.info('request: %s', args)
        return {'content': [{'type': 'text', 'text': 'Sent.'}]}

    return request
