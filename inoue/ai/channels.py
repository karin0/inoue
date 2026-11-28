'''The commands that change the members of a channel, a topic of a supergroup
or a supergroup without topics, where the owner and the agents of the bots of
`REMOTE_AGENT_BOTS` talk. Each bot keeps only its own agents as members, so the
owner addresses `/join` and `/leave` to one bot, as in `/join@<bot>`, while
`/discuss` without a bot toggles discussion on each bot, and `/name` without a
bot names the channel on each bot. A topic is either a
channel, which stays one after its last member leaves, or the topic of a
session, since the session of a group sees the ids from Telegram, and the record
gives the messages of a channel its own.'''

from telegram import Message
from telegram.constants import ChatType

from bot import MessageArg, Responder, bot, command
from inoue.db import db

from . import remote
from .agents import agent_with_id, channel_id, is_id
from .history import thread


def channel_of(msg: Message) -> int | None:
    '''The channel of the topic of `msg`.'''
    return db.ai_channel(msg.chat_id, thread(msg))


def bot_channel(msg: Message) -> int | None:
    '''The channel of `msg` when a bot of `REMOTE_AGENT_BOTS` sent it there.'''
    return channel_of(msg) if (u := msg.from_user) is not None and u.id in remote.bots else None


def _unaddressed(rs: Responder, msg: Message, name: str) -> str | None:
    '''The reply to the command `name` in a supergroup when it names no bot.'''
    if msg.chat.type == ChatType.SUPERGROUP and '@' not in rs.get_text().split(maxsplit=1)[0]:
        return f'Address the command to one bot, as in /{name}@{bot.username}.'
    return None


@command
async def handle_join(rs: Responder, msg: Message, arg: MessageArg):
    '''Agent: Adds an agent to the channel of this topic'''
    t = thread(msg)
    if msg.chat.type != ChatType.SUPERGROUP or msg.guest_query_id is not None:
        return await rs.reply_cached('A channel is a topic of a supergroup.')
    if (refusal := _unaddressed(rs, msg, 'join')) is not None:
        return await rs.reply_cached(refusal)
    if db.get_ai_session(msg.chat_id, t) is not None or db.is_ai_chat(msg.chat_id, t):
        return await rs.reply_cached(
            'This topic has a session or AI mode, so a channel needs another topic.'
        )
    if not arg:
        return await rs.reply_cached('Give the id of an agent.')
    if (agent := agent_with_id(arg)) is None:
        return await rs.reply_cached(f'No agent {arg}.')
    channel, joined = db.join_ai_channel(msg.chat_id, t, agent)
    if not joined:
        return await rs.reply_cached(f'Agent {arg} is in channel {channel_id(channel)} already.')
    await rs.reply_cached(f'Agent {arg} joined channel {channel_id(channel)}.')


@command
async def handle_discuss(rs: Responder, msg: Message):
    '''Agent: Toggles whether a message of an agent here starts a turn of each other agent'''
    if (toggled := db.toggle_ai_discussion(msg.chat_id, thread(msg))) is None:
        return await rs.reply_cached('This topic is no channel.')
    channel, on = toggled
    await rs.reply_cached(
        f'Discussion is {"on" if on else "off"} in channel {channel_id(channel)}.'
    )


async def name_channel(rs: Responder, channel: int):
    '''Gives the channel the id that `/name` holds, or shows its id. `/name`
    without a bot names the channel on each bot, so the bots give it one id.'''
    if arg := rs.get_arg():
        if not is_id(arg):
            return await rs.reply_cached(
                'A channel id has up to 32 letters, digits, underscores and hyphens, and '
                'starts with a letter.'
            )
        if not db.set_ai_channel_id(channel, arg):
            return await rs.reply_cached(f'Another channel is #{arg}.')
    await rs.reply_cached(f'This channel is {channel_id(channel)}.')


@command
async def handle_leave(rs: Responder, msg: Message, arg: MessageArg):
    '''Agent: Removes an agent from the channel of this topic'''
    if (refusal := _unaddressed(rs, msg, 'leave')) is not None:
        return await rs.reply_cached(refusal)
    if not arg:
        return await rs.reply_cached('Give the id of an agent.')
    if (agent := agent_with_id(arg)) is None or (
        channel := db.leave_ai_channel(msg.chat_id, thread(msg), agent)
    ) is None:
        return await rs.reply_cached(f'No agent {arg} in this topic.')
    await rs.reply_cached(f'Agent {arg} left channel {channel_id(channel)}.')
