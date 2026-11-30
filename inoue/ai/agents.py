'''The ids and the names of the agents, each of which runs the session of one
topic of the private chat of `USER_ID`, or of the guest messages of a chat that
`/name` made an agent. `/name` gives an agent its id and its name, and the agent
may give itself a name or remove it. An agent without an id has the id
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
from .chat_tools import AgentKey, Fields, ToolResult, error

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from claude_agent_sdk import SdkMcpTool

NAME_CHARS = 64
# The topic of the session of the guest messages of a chat, which no topic of
# Telegram has, so that it differs from the session of the chat itself.
GUEST_TOPIC = -1

_ID = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,31}')
_TOPIC = re.compile(r'topic-(\d+)')


def _row(agent: AgentKey) -> tuple[int, int, str | None, str | None]:
    row = db.ai_agent(agent)
    # An agent stays with the row of its session.
    assert row is not None
    return row


def agent_id(agent: AgentKey) -> str:
    _, thread_id, id, _ = _row(agent)
    return id or f'topic-{thread_id}'


def given_name(agent: AgentKey) -> str | None:
    '''The name that `/name` or the agent itself gave the agent.'''
    return _row(agent)[3]


def alone(chat_id: int) -> bool:
    '''Whether only `USER_ID` writes in the chat and reads the answers there,
    as in the private chat of `USER_ID` with the bot, so that its sessions are
    trusted with what only `USER_ID` may see or steer. Each topic of such a
    chat runs an agent.'''
    return chat_id == USER_ID


def guest(thread_id: int) -> bool:
    '''Whether the session of the topic `thread_id` answers the guest messages
    of its chat, where the bot answers each with one inline message and cannot
    post otherwise. The bot is no member of the chat, so a post fails, except
    in a private chat, whose id is that of its peer, where it would go to the
    bot's own chat with the peer.'''
    return thread_id == GUEST_TOPIC


def agent_of(chat_id: int, thread_id: int) -> AgentKey | None:
    '''The agent that runs the session of the topic, which needs a row of the
    session. Every topic where only `USER_ID` writes has an agent, and another
    has one once `/name` gives it an id.'''
    if (key := db.ai_session_key(chat_id, thread_id)) is None:
        return None
    agent = AgentKey(key)
    return agent if alone(chat_id) or _row(agent)[2] is not None else None


def reached(agent: AgentKey) -> bool:
    '''Whether the texts of other agents, the `notify` texts, the tasks and the
    wakes reach the agent, which needs the bot to post in its topic without a
    message to answer, as it cannot in the chat of guest messages.'''
    return not guest(place_of(agent)[1])


def place_of(agent: AgentKey) -> tuple[int, int]:
    '''The chat and the topic of the session of the agent.'''
    chat_id, thread_id, _, _ = _row(agent)
    return chat_id, thread_id


def agent_name(agent: AgentKey | None) -> str:
    '''The name of `agent`, or of the bot without an agent.'''
    return (agent is not None and given_name(agent)) or bot.bot.first_name


def isolated(agent: AgentKey) -> bool:
    '''Whether `/isolate` isolated the agent, which reads then only what it
    wrote itself of what the agents share.'''
    return db.ai_isolated(agent)


def agent_with_id(id: str) -> AgentKey | None:
    '''The agent with the agent id `id` that the texts of other agents
    reach.'''
    if (m := _TOPIC.fullmatch(id)) is None:
        key = db.ai_agent_with_id(id)
        return None if key is None or not reached(agent := AgentKey(key)) else agent
    agent = agent_of(USER_ID, int(m[1]))
    return agent if agent is not None and _row(agent)[2] is None else None


def channel_id(channel: int) -> str:
    '''The id of the channel, or its number without one.'''
    return f'#{db.get_ai_channel_id(channel) or channel}'


def channels_of(agent: AgentKey) -> list[str]:
    '''The ids of the channels of the agent.'''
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


def name_tool(agent: AgentKey) -> SdkMcpTool[NameArgs]:
    @tool(
        'name',
        'Set the `name` of `bot` in your turns. An empty `name` resets it.',
        NameArgs,
    )
    async def name(args: NameArgs) -> ToolResult:
        given = args['name'].strip() or None
        if given is not None and not is_name(given):
            return error(f'A name is one line of up to {NAME_CHARS} characters.')
        db.set_ai_agent_name(agent, given)
        log.info('ai: agent %d: name: %s', agent, given)
        return {
            'content': [{'type': 'text', 'text': f'Your name is {visible(agent_name(agent))}.'}]
        }

    return name


class AgentsArgs(TypedDict):
    pass


def listed(agents: Iterable[AgentKey]) -> list[dict[str, str]]:
    '''The id and the name, when it has one, of each agent of `agents`.'''
    found: list[dict[str, str]] = []
    for a in sorted(agents):
        fields = {'id': agent_id(a)}
        if (name := given_name(a)) is not None:
            fields['name'] = visible(name)
        found.append(fields)
    return found


async def _remote(by: AgentKey, to: remote.Bot) -> list[Fields]:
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


def agents_tool(by: AgentKey, opened: Callable[[], Iterable[AgentKey]]) -> SdkMcpTool[AgentsArgs]:
    '''The agents tool of the agent `by`, where `opened` gives the open agents
    of this bot.'''

    @tool('agents', 'List the agents.', AgentsArgs)
    async def agents(_: AgentsArgs) -> ToolResult:
        keys = sorted(opened())
        found: list[Fields] = []
        for a, agent in zip(keys, listed(keys), strict=True):
            found.append({**agent, 'channels': ids} if (ids := channels_of(a)) else dict(agent))
        for others in await asyncio.gather(*(_remote(by, b) for b in remote.bots.values())):
            found += others
        return {'content': [{'type': 'text', 'text': json.dumps(found, ensure_ascii=False)}]}

    return agents
