'''The commands that change the members of a channel, a topic of the private
chat of `USER_ID` where the owner talks to several agents. A topic has either a
session or members, since the bot posts what an agent writes only in the topic
of its session.'''

from telegram import Message

from bot import MessageArg, Responder, command
from inoue.db import db
from inoue.env import USER_ID

from .agents import channel_id, thread_of
from .history import thread


def is_channel(msg: Message) -> bool:
    return msg.chat_id == USER_ID and db.has_ai_channel(thread(msg))


@command
async def handle_join(rs: Responder, msg: Message, arg: MessageArg):
    '''Agent: Adds an agent to the channel of this topic'''
    t = thread(msg)
    if msg.chat_id != USER_ID or msg.guest_query_id is not None:
        return await rs.reply_cached('A channel is a topic of the private chat.')
    if db.get_ai_session(USER_ID, t) is not None:
        return await rs.reply_cached('This topic has a session, so a channel needs another topic.')
    if not arg:
        return await rs.reply_cached('Give the id of an agent.')
    if (agent := thread_of(arg)) is None:
        return await rs.reply_cached(f'No agent {arg}.')
    if not db.join_ai_channel(t, agent):
        return await rs.reply_cached(f'Agent {arg} is in channel {channel_id(t)} already.')
    await rs.reply_cached(f'Agent {arg} joined channel {channel_id(t)}.')


@command
async def handle_discuss(rs: Responder, msg: Message):
    '''Agent: Toggles whether a message of an agent here starts a turn of each other agent'''
    t = thread(msg)
    if msg.chat_id != USER_ID or (on := db.toggle_ai_discussion(t)) is None:
        return await rs.reply_cached('This topic is no channel.')
    await rs.reply_cached(f'Discussion is {"on" if on else "off"} in channel {channel_id(t)}.')


@command
async def handle_leave(rs: Responder, msg: Message, arg: MessageArg):
    '''Agent: Removes an agent from the channel of this topic'''
    t = thread(msg)
    if not arg:
        return await rs.reply_cached('Give the id of an agent.')
    if (
        msg.chat_id != USER_ID
        or (agent := thread_of(arg)) is None
        or not db.leave_ai_channel(t, agent)
    ):
        return await rs.reply_cached(f'No agent {arg} in this topic.')
    await rs.reply_cached(f'Agent {arg} left channel {channel_id(t)}.')
