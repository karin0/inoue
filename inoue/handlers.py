import asyncio
import sys

from pathlib import Path

from telegram import (
    CallbackQuery,
    ChosenInlineResult,
    InlineQuery,
    Message,
    MessageOriginChannel,
)
from telegram.constants import ChatType, MessageEntityType

from bot import (
    CallbackData,
    Responder,
    VoicePayload,
    bot,
    callback_query,
    dispatch_callback,
    get_route,
    shorten,
)

from .ai import CWD as AI_CWD
from .ai import (
    channel_of,
    handle_ai,
    handle_channel,
    handle_visitor,
    is_answer,
    joins_album,
    thread,
)
from .commands import dispatch_cmd, handle_help
from .ctx import Sender, get_context, is_admin
from .db import db
from .env import CHAN_ID, GROUP_ID, USER_ID
from .inoue import render_receipt
from .log import log
from .md import take as take_md
from .merge import check_merge
from .render import handle_render_doc, handle_render_group, handle_render_inline_query
from .request import QUIET, classify, classify_link, remarks_on_media
from .rg import search
from .sticker import StickerRequest, make_sticker
from .text import pre_block
from .voice import VoiceRequest, convert
from .voice_args import VoiceArgs
from .ytdlp import VideoRequest, download, handle_yt_chosen_result, handle_yt_inline_query

# A message containing this is ignored, so a reply to media can chat without converting it.
SKIP_MARK = '\N{CAT}\N{ZERO WIDTH JOINER}\N{BLACK LARGE SQUARE}'

'''
Responders are only present when handling the following events, and shall not be
used on other paths:

- message
- edit_message
- callback_query (with an accessible message or inline message)
- chosen_inline_result
- guest_message

For callback queries with an inline message and `guest_message`, `InlineResponder`
is used to enable (almost) seamless replying by editing the same inline message.

For callback queries with an `InaccessibleMessage`, we pass `None` to the dispatcher,
so exceptions may be raised by the `Route` if the handler requires it.

Technically we could create a `Responder` for channel posts and inline queries,
but we don't think they should be responded to for now.
'''


async def handle_post(channel_post: Message, sender: Sender | None):
    if sender is not None and sender.id in (USER_ID, CHAN_ID):
        await handle_render_doc(channel_post)


async def handle_msg(rs: Responder, direct: bool = True):
    context = get_context()
    if (msg := rs.get_message()) is None:
        raise ValueError(f'handle_msg: no message: {rs}')
    log.debug('handle_msg: rs: %s, sender: %s', rs, context.sender)

    # `render` handles Doc messages that are forwarded from CHAN_ID to its discussion group.
    if (
        isinstance(origin := msg.forward_origin, MessageOriginChannel)
        and msg.is_automatic_forward
        and msg.chat_id == GROUP_ID
        and origin.chat.id == CHAN_ID
    ):
        return await handle_render_group(rs, msg, origin.message_id)

    # A part of a long text that a client cut goes to /md, even when it reads
    # as a command.
    if (coro := take_md(rs, msg)) is not None:
        return await coro

    # Reroute if the text starts with a command.
    # This allows commands to be sent as any styled text (pre/quote), rather than
    # a canonical BOT_COMMAND entity.
    if (route := get_route(rs)) is not None:
        return await route(rs)

    # Check if this session is in merge mode and handle the media message
    if (coro := check_merge(msg)) is not None:
        return await coro

    # In a channel of agents, every message with content goes to the agents in
    # it, and an edit leaves their turns as they were. A command that names a
    # bot and that no route took is for another bot there.
    if AI_CWD is not None and (channel := channel_of(msg)) is not None:
        text = rs.get_text().strip()
        if (
            context.update.edited_message is not None
            or not (text or msg.effective_attachment is not None)
            or text.startswith('/')
            and '@' in text.split(maxsplit=1)[0]
        ):
            return None
        return await handle_channel(rs, msg, text, channel)

    if (
        msg.chat.type != ChatType.PRIVATE
        and direct
        and not (
            strip_mention(rs, msg)
            or (m := msg.reply_to_message) is not None
            and (u := m.from_user) is not None
            and u.id == bot.bot.id
            or joins_album(msg)
        )
    ):
        # For a message update in an ordinary group, we only handle it if a command is matched,
        # we are mentioned, or we are replied to, where an album counts as one message. Otherwise
        # we will get flooded when we are added as admins.
        log.debug('Not mentioned: %s', msg)
        return None

    if msg.via_bot is not None:
        log.debug('Via bot: %s', msg)
        return None

    # When `AI_CWD` is set, the host's text in a guest message goes to Claude
    # unless it asks for a conversion, and in a chat or topic in AI mode, where
    # only commands convert, every message with content goes to Claude. A reply
    # to an answer continues the conversation, so it goes to Claude as well,
    # also from a visitor, whose text that asks for no conversion goes to Claude
    # too where the host has a session or AI mode. An edit leaves the turn that
    # answered the message as it was.
    text = rs.get_text().strip()
    host = AI_CWD is not None and context.sender_is_host()
    guest = host and msg.guest_query_id is not None
    ai_mode = host and not guest and db.is_ai_chat(msg.chat_id, thread(msg))
    # The skip mark keeps a message from a conversion, which AI mode never runs.
    if SKIP_MARK in text and not ai_mode:
        return None
    request = None if ai_mode else classify(msg, text, chatting=guest)
    content = bool(text) or msg.effective_attachment is not None
    if (guest or ai_mode) and (
        text and request is None or content and (ai_mode or is_answer(msg.reply_to_message))
    ):
        if context.update.edited_message is not None:
            return None
        return await handle_ai(rs, msg, text)
    if ai_mode:
        return None
    if (
        AI_CWD is not None
        and context.sender_is_visitor()
        and context.update.edited_message is None
        and content
        and await handle_visitor(
            rs, msg, text, asks=bool(text) and classify(msg, text, chatting=True) is None
        )
    ):
        return None

    match request:
        case VoiceRequest():
            return await convert(rs, request)
        case StickerRequest():
            return await make_sticker(rs, request)

    # ID Bot
    if origin is not None:
        return await rs.reply_cached(*pre_block(str(origin)))

    if not text:
        if (
            msg.forum_topic_created
            or msg.forum_topic_edited
            or msg.forum_topic_closed
            or msg.forum_topic_reopened
        ):
            log.debug('Ignoring forum_topic: %s', msg)
            return None

        return await rs.reply(media=VoicePayload(Path('out.ogg')))

    if isinstance(request, VideoRequest):
        return await download(rs, request.url, quiet=request.silent)

    if remarks_on_media(msg):
        return None

    # The sender's identity comes from the `context`, since for a relayed callback
    # query `msg` is the bot's own message that carries the button.
    if context.sender_is_visitor():
        return await handle_help(rs)

    if not context.sender_is_host():
        log.error('handle_msg: unauthorized update: %s', context)
        return None

    # Administration is only allowed in the host's private chat with the bot.
    if not is_admin(context.update, msg):
        log.info('handle_msg: no request outside the private chat: %s', shorten(text))
        return None

    if text == '/Please log out now/':
        # Be careful, since you won't be able to log in again within 10 minutes.
        await rs.reply_cached('See you next time!')
        if await bot.log_out():
            log.info('log_out: success')
            sys.exit(1)
        else:
            log.error('log_out: failed')
        return None

    if text.startswith('/'):
        return await dispatch_cmd(rs)

    if '\n' not in text:
        return await search(rs, text)

    await rs.reply_cached(*pre_block(render_receipt(text)))


def _link(query: str) -> tuple[str, VoiceArgs | None, bool] | None:
    '''The URL that an inline query asks for, the parameters of its voice when it
    asks for the voice, and whether the results drop the URL from their caption.'''
    match classify_link(query):
        case VideoRequest(url):
            voice = None
        case VoiceRequest(source=str(url), args=voice):
            pass
        case _:
            return None
    return url, voice, QUIET in query.split()


async def handle_inline_query(query: InlineQuery):
    if data := query.query.strip():
        if (link := _link(data)) is not None:
            await handle_yt_inline_query(query, *link)
        else:
            await handle_render_inline_query(query, data)


async def handle_chosen_inline(rs: Responder | None, result: ChosenInlineResult):
    result_id = result.result_id
    if result_id.startswith('yt_'):
        if rs is not None and (link := _link(result.query.strip())) is not None:
            await handle_yt_chosen_result(result_id, *link, rs)
        else:
            log.warning('Invalid chosen inline result: %s', result)
    elif not result_id.startswith('noop'):
        log.error('Bad chosen inline result: %s', result)


def strip_mention(rs: Responder, msg: Message) -> bool:
    # ruff: noqa: E741
    if msg.text:
        text, entities = msg.text, msg.entities
    elif msg.caption:
        text, entities = msg.caption, msg.caption_entities
    else:
        return False

    text = text.encode('utf-16-le')
    for ent in entities:
        if ent.type == MessageEntityType.MENTION:
            l = ent.offset << 1
            r = (ent.offset + ent.length) << 1
            part = text[l:r].decode('utf-16-le')
            if part == '@' + bot.username:
                left = text[:l].decode('utf-16-le').rstrip()
                right = text[r:].decode('utf-16-le').lstrip()
                text = (left + ' ' + right).strip()
                log.info('strip_mention: extracted text: %s', text)
                rs.set_text(text)
                return True
    return False


async def handle_guest(rs: Responder, msg: Message):
    log.debug('handle_guest: %s', rs)
    # Guest messages may mention or reply to us.
    strip_mention(rs, msg)
    await handle_msg(rs, direct=False)


async def handle_callback_query(rs: Responder | None, query: CallbackQuery):
    log.debug('inline callback: %r', query)
    if not (data := query.data):
        return await query.answer()

    try:
        if rs is not None and (coro := dispatch_callback(rs, data)) is not None:
            return await coro
        log.warning('Bad callback query: %s, %s', data, rs)
    except Exception:
        await query.answer('Error', show_alert=True)
        raise


@callback_query('relay')
def handle_relay_callback(query: CallbackQuery, data: CallbackData, rs: Responder):
    text = data[data.index('_') + 1 :]
    log.debug('relay: %s', text)
    rs.set_text(text)
    return asyncio.gather(handle_msg(rs, direct=False), query.answer())
