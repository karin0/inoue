import atexit
import fcntl
import os
import time

from typing import TYPE_CHECKING

from telegram import MessageOriginChannel, Update, User
from telegram.constants import ChatID, ChatType
from telegram.ext import BaseHandler, ContextTypes

from bot import Responder, app, bot, effective_sender, shorten

from . import media, merge, misc, run  # noqa: F401
from .ai import (
    agent_bot,
    bot_channel,
    channel_of,
    handle_bot_message,
    handle_reaction,
    handle_remote,
    handle_widget_query,
    record,
)
from .commands import handle_help
from .ctx import Sender, use_context
from .env import (
    CHAN_ID,
    GROUP_ID,
    IGNORE_CHAT_IDS,
    LOCK_FILE,
    ME,
    USER_ID,
    VISITOR_USER_IDS,
    confine,
)
from .handlers import (
    handle_callback_query,
    handle_chosen_inline,
    handle_guest,
    handle_inline_query,
    handle_msg,
    handle_post,
)
from .log import log, notify

if TYPE_CHECKING:
    from typing import TextIO


async def handle_update(update: Update, _: ContextTypes.DEFAULT_TYPE):
    t0 = time.perf_counter()
    rs = Responder.create(update)

    effective_msg = update.effective_message
    src = None
    sender_id = None
    sender_name = None
    from_bot = False
    valid = False

    if (sender := effective_sender(update)) is not None:
        sender_id = sender.id
        if isinstance(sender, User):
            sender_name = sender.full_name
            src = f'{sender_name} ({sender.name} {sender_id})'
            valid = sender_id == USER_ID
            from_bot = sender.is_bot
        else:  # Chat
            sender_name = sender.title
            src = f'{sender_name} [{sender.type} {sender_id}]'

    if (chat := update.effective_chat) is not None:
        if chat.id in IGNORE_CHAT_IDS:
            return

        if chat.id != sender_id:
            src2 = f'{chat.title} {{{chat.type} {chat.id}}}'
            src = f'{src} @ {src2}' if src else src2

        if not valid:
            # Only `handle_msg` accepts messages that are not from USER_ID.
            # The channel itself must be the sender, since the sender of a
            # callback query is whoever pressed a button under its post.
            valid = sender_id == CHAN_ID and (
                chat.id == CHAN_ID
                # The content must be from CHAN_ID to be trusted, even if
                # auto-forwarded to GROUP_ID.
                # Note that we may only receive such updates if we are an admin
                # or the privacy mode is disabled.
                or chat.id == GROUP_ID
                and (msg := effective_msg)
                and (from_user := msg.from_user)
                and from_user.id == ChatID.SERVICE_CHAT
                and msg.is_automatic_forward
                and isinstance(origin := msg.forward_origin, MessageOriginChannel)
                and origin.chat.id == CHAN_ID
            )

    if not valid and (msg := update.message) is not None and agent_bot(msg) is not None:
        valid = True

    # Only USER_ID and the bots of `REMOTE_AGENT_BOTS` write in a channel, whose
    # turns allow the shell.
    if in_channel := effective_msg is not None and channel_of(effective_msg) is not None:
        valid = sender_id == USER_ID or (
            (msg := update.message or update.edited_message) is not None
            and bot_channel(msg) is not None
        )

    if is_visitor := not valid and not in_channel and sender_id in VISITOR_USER_IDS:
        src = f'{src} (visitor)'
        valid = True

    sender = Sender(sender_id, sender_name or '', is_visitor) if sender_id is not None else None

    log.trace('Update from %s: %s', src, update)

    if not valid:
        # The bot receives the service message of each topic that it opens.
        if sender_id == bot.bot.id:
            return
        # Bot to Bot Communication Mode, which `REMOTE_AGENT_BOTS` needs, also
        # delivers every message of another bot in a group where this bot is an
        # admin or has Group Privacy Mode off.
        if from_bot and chat is not None and chat.type != ChatType.PRIVATE and not in_channel:
            return
        log.warning(
            'Drop unauthorized update from %s: %s\nSender: %s\nChat: %s', src, update, sender, chat
        )
        return

    with use_context(update, rs, sender):
        try:
            try:
                await dispatch(update, rs, sender, src)
            except (PermissionError, ValueError) as e:
                log.exception('Error: %s: %s\nFrom: %s', type(e).__name__, e, src)
                if rs is not None:
                    await handle_help(rs)
        except Exception as e:
            with notify.revocable():
                # Can be edited to successful responses later after user edits
                log.exception('handle_update: %s: %s\nFrom: %s', type(e).__name__, e, src)

    log.debug('Exiting after %.3f secs', time.perf_counter() - t0)


async def dispatch(update: Update, rs: Responder | None, sender: Sender | None, src: str | None):
    def _rs():
        if rs is None:
            raise ValueError(f'No responder for update: {update}')
        return rs

    if (msg := update.message) is not None and (bot_id := agent_bot(msg)) is not None:
        log.info('%s: agent bot %s', src, shorten(msg.text))
        await handle_remote(msg, bot_id)
    elif (msg := update.message or update.edited_message) is not None and (
        channel := bot_channel(msg)
    ) is not None:
        log.info('%s: channel bot %s', src, shorten(msg.text))
        record(msg)
        # An edit leaves the turns as they were.
        if msg is update.message:
            handle_bot_message(msg, channel)
    elif (msg := update.message) is not None:
        log.info('%s: msg %s', src, shorten(msg.text))
        record(msg)
        await handle_msg(_rs())
    elif (msg := update.edited_message) is not None:
        log.info('%s: edited %s', src, shorten(msg.text))
        record(msg)
        await handle_msg(_rs())
    elif (post := update.channel_post) is not None:
        log.info('%s: channel post %s', src, shorten(post.text))
        await handle_post(post, sender)
    elif (post := update.edited_channel_post) is not None:
        log.info('%s: edited post %s', src, shorten(post.text))
        await handle_post(post, sender)
    elif (callback := update.callback_query) is not None:
        log.info('%s: callback %s', src, callback.data)
        await handle_callback_query(_rs(), callback)
    elif (query := update.inline_query) is not None:
        log.info('%s: inline %s', src, query.query)
        await handle_inline_query(query)
    elif (chosen := update.chosen_inline_result) is not None:
        log.info('%s: chosen %s %s', src, chosen.result_id, chosen.query)
        await handle_chosen_inline(rs, chosen)
    elif (msg := update.guest_message) is not None:
        log.info('%s: guest message %s', src, shorten(msg.text))
        await handle_guest(_rs(), msg)
    elif (reaction := update.message_reaction) is not None:
        log.info('%s: reaction %s', src, reaction.message_id)
        handle_reaction(reaction)
    elif (query := update.api_kwargs.get('widget_query')) is not None:
        log.info('%s: widget query %s', src, query['data'])
        await handle_widget_query(query)
    else:
        log.warning('%s: unhandled: %s', src, update)


# The updates that `dispatch` handles, where Telegram sends a reaction only when
# the list names it.
UPDATES = (
    Update.MESSAGE,
    Update.EDITED_MESSAGE,
    Update.CHANNEL_POST,
    Update.EDITED_CHANNEL_POST,
    Update.CALLBACK_QUERY,
    Update.INLINE_QUERY,
    Update.CHOSEN_INLINE_RESULT,
    Update.GUEST_MESSAGE,
    Update.MESSAGE_REACTION,
    'widget_query',
)


class Handler(BaseHandler):
    def check_update(self, update):
        return True


def init_app():
    app.add_handler(Handler(handle_update))


def get_lock():
    # The kernel drops the lock when the process dies, so the lock is never stale,
    # and the file keeps the pid of a process that was killed.
    fp = open(LOCK_FILE, 'a+')  # noqa: SIM115
    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fp.seek(0)
    if pid := fp.read():
        log.warning('%s was killed as pid %s', ME, pid)
    fp.truncate(0)
    fp.write(str(os.getpid()))
    fp.flush()
    atexit.register(drop_lock, fp)


def drop_lock(fp: TextIO):
    fp.truncate(0)
    fp.close()


def main():
    # Every module has read its configuration on import.
    confine(os.environ)
    log.info('Starting %s...', ME)
    get_lock()
    init_app()
    app.run_polling(allowed_updates=UPDATES)
    log.info('%s is exiting.', ME)


if __name__ == '__main__':
    main()
