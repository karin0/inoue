'''The ids and the names of the agents of the private chat of `USER_ID`, each of
which runs the session of one topic. `/name` gives an agent its id and its name,
and the agent may give itself a name or remove it. An agent without an id has the id
`topic-<topic>`, and one without a name has the name of the bot.'''

import asyncio
import json
import re

from typing import TYPE_CHECKING, TypedDict

from claude_agent_sdk import tool

from bot import bot
from inoue.db import db
from inoue.env import USER_ID
from inoue.log import log
from inoue.text import visible

from . import remote
from .chat_tools import Fields, ToolResult, error

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from claude_agent_sdk import SdkMcpTool

NAME_CHARS = 64

_ID = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,31}')
_TOPIC = re.compile(r'topic-(\d+)')


def agent_id(thread_id: int) -> str:
    return db.get_ai_agent_id(USER_ID, thread_id) or f'topic-{thread_id}'


def agent_of(chat_id: int, thread_id: int) -> int | None:
    '''The agent that runs the session of the topic, which only the private chat
    of `USER_ID` has.'''
    return thread_id if chat_id == USER_ID else None


def agent_name(agent: int | None) -> str:
    '''The name of `agent`, or of the bot outside the private chat of `USER_ID`.'''
    return (agent is not None and db.get_ai_agent_name(USER_ID, agent)) or bot.bot.first_name


def isolated(agent: int) -> bool:
    '''Whether `/isolate` isolated the agent of the topic `agent`, which reads
    then only what it wrote itself of what the agents share.'''
    return db.ai_isolated(USER_ID, agent)


def thread_of(agent: str) -> int | None:
    '''The topic of the agent `agent`, among the topics with a session.'''
    if (m := _TOPIC.fullmatch(agent)) is None:
        return db.ai_agent_thread(USER_ID, agent)
    t = int(m[1])
    row = db.get_ai_session(USER_ID, t)
    return t if row is not None and db.get_ai_agent_id(USER_ID, t) is None else None


def channel_id(channel: int) -> str:
    '''The id of the channel, or its number without one.'''
    return f'#{db.get_ai_channel_id(channel) or channel}'


def channels_of(agent: int) -> list[str]:
    '''The ids of the channels of the agent of the topic `agent`.'''
    return [channel_id(c) for c, _, _ in db.ai_channels_of(agent)]


def is_id(agent: str) -> bool:
    '''Whether an agent may have the id `agent`.'''
    return _ID.fullmatch(agent) is not None


def is_name(name: str) -> bool:
    '''Whether an agent may have the name `name`.'''
    return bool(name) and '\n' not in name and len(name) <= NAME_CHARS


def valid(agent: str) -> bool:
    '''Whether `/name` may give `agent`, which leaves `topic-<topic>` to the
    agents without an id.'''
    return is_id(agent) and _TOPIC.fullmatch(agent) is None


class NameArgs(TypedDict):
    name: str


def name_tool(agent: int) -> SdkMcpTool[NameArgs]:
    @tool(
        'name',
        'Set the `name` of `bot` in your turns. An empty `name` resets it.',
        NameArgs,
    )
    async def name(args: NameArgs) -> ToolResult:
        given = args['name'].strip() or None
        if given is not None and not is_name(given):
            return error(f'A name is one line of up to {NAME_CHARS} characters.')
        db.set_ai_agent_name(USER_ID, agent, given)
        log.info('ai: agent %d: name: %s', agent, given)
        return {
            'content': [{'type': 'text', 'text': f'Your name is {visible(agent_name(agent))}.'}]
        }

    return name


class AgentsArgs(TypedDict):
    pass


def listed(threads: Iterable[int]) -> list[dict[str, str]]:
    '''The id and the name, when it has one, of the agent of each topic of
    `threads`.'''
    agents: list[dict[str, str]] = []
    for t in sorted(threads):
        agent = {'id': agent_id(t)}
        if (name := db.get_ai_agent_name(USER_ID, t)) is not None:
            agent['name'] = visible(name)
        agents.append(agent)
    return agents


async def _remote(by: int, to: remote.Bot) -> list[Fields]:
    '''The open agents of the bot `to` as the agent `by` asks for them, with
    the ids that this bot gives them.'''
    try:
        found = await remote.call(to.id, 'agents', {}, by=agent_id(by))
    except ValueError as e:
        log.warning('ai: bot %d: agents: %s', to.id, e)
        return []
    if not isinstance(found, list):
        log.warning('ai: bot %d: agents: not a list', to.id)
        return []
    agents: list[Fields] = []
    for agent in found:
        match agent:
            case {'id': str(id), 'name': str(name)} if len(agent) == 2:
                agents.append({'id': remote.Remote(to.id, id).id, 'name': name})
            case {'id': str(id)} if len(agent) == 1:
                agents.append({'id': remote.Remote(to.id, id).id})
            case _:
                log.warning('ai: bot %d: agents: bad agent: %s', to.id, agent)
    return agents


def agents_tool(by: int, threads: Callable[[], Iterable[int]]) -> SdkMcpTool[AgentsArgs]:
    '''The agents tool of the agent `by`, where `threads` gives the topics of
    the open agents of this bot.'''

    @tool('agents', 'List the agents.', AgentsArgs)
    async def agents(_: AgentsArgs) -> ToolResult:
        topics = sorted(threads())
        found: list[Fields] = []
        for t, agent in zip(topics, listed(topics), strict=True):
            found.append({**agent, 'channels': ids} if (ids := channels_of(t)) else dict(agent))
        for others in await asyncio.gather(*(_remote(by, b) for b in remote.bots.values())):
            found += others
        return {'content': [{'type': 'text', 'text': json.dumps(found, ensure_ascii=False)}]}

    return agents
