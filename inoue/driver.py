import asyncio

from typing import TYPE_CHECKING

from telegram.error import NetworkError

from bot import Driver, MediaPayload, Responder, bot, register

from .ctx import get_context
from .env import ME, MEDIA_STAGING_CHAT_ID, MEDIA_STAGING_MESSAGE_THREAD_ID, USER_ID, encode_id
from .log import do_notify, is_debug, log, notify
from .mtproto import mtproto
from .store import DataStore

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from telegram import Message, Update


class DriverImpl(DataStore, Driver):
    __slots__ = ()

    def post_init(self):
        from .commands import set_commands, stats

        log.info('%s initiated: %s', ME, bot.bot)
        tasks: list[Awaitable] = [set_commands(bot)]
        if mtproto is not None:
            tasks.append(mtproto.start())
        if not is_debug:
            tasks.append(do_notify(*stats(bot.bot, f'{ME} initiated')))
        return asyncio.gather(*tasks)

    async def post_stop(self):
        from .ai import stop

        await stop()
        if mtproto is not None:
            await mtproto.stop()
        self.close()
        log.info('%s stopped.', ME)

    @staticmethod
    def on_error(e: Exception | None):
        if isinstance(e, NetworkError):
            with notify.suppress():
                log.error('Network error: %s: %s', type(e).__name__, e)
        elif isinstance(e, Exception):
            log.error('Exception: %s: %s', type(e).__name__, e, exc_info=e)
        else:
            log.error('Unknown error: %s', e)

    @staticmethod
    def on_sent(message: Message, /):
        from .history import record

        record(message)

    @staticmethod
    def on_deleted(chat_id: int, message_id: int, /):
        from .history import forget

        forget(chat_id, message_id)

    @staticmethod
    def message_key(chat_id: int, message_id: int) -> str:
        return f'{encode_id(chat_id)}-{message_id}'

    @staticmethod
    def get_update(rs: Responder | None, /, *, public: bool) -> Update:
        update = get_context().update
        if not (public or ((u := update.effective_user) is not None and u.id == USER_ID)):
            raise PermissionError('Unauthorized')
        return update

    @staticmethod
    def stage_media(payload: MediaPayload, /, *, caption: str | None) -> Awaitable[Message]:
        return payload.send(
            MEDIA_STAGING_CHAT_ID,
            message_thread_id=MEDIA_STAGING_MESSAGE_THREAD_ID,
            caption=caption,
            disable_notification=get_context().sender_is_host(),
        )

    @staticmethod
    def stage_message(chat_id: int, message_id: int) -> Awaitable[Message]:
        return bot.forward_message(
            MEDIA_STAGING_CHAT_ID,
            chat_id,
            message_id,
            message_thread_id=MEDIA_STAGING_MESSAGE_THREAD_ID,
            disable_notification=get_context().sender_is_host(),
        )


driver = DriverImpl()
register(driver)
