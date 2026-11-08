import logging
import os

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from telegram import Message, Update

    from .payload import MediaPayload
    from .responder import Responder

log = logging.getLogger('bot')

# PTB reads every duration as a `timedelta` once a program opts in.
os.environ['PTB_TIMEDELTA'] = 'true'


class Driver(Protocol):
    __slots__ = ()

    def __setitem__(self, key: str, value: str) -> None: ...
    def __getitem__(self, key: str) -> str: ...

    def get(self, key: str) -> str | None: ...
    def discard(self, key: str) -> None: ...

    def post_init(self) -> Awaitable[object]: ...
    def post_stop(self) -> Awaitable[None]: ...

    @staticmethod
    def on_error(e: Exception | None) -> None: ...

    @staticmethod
    def on_sent(message: Message, /) -> None:
        '''Receives each message that a Bot API call sends or edits.'''

    @staticmethod
    def on_deleted(chat_id: int, message_id: int, /) -> None:
        '''Receives each message that `EditHandle.delete` deletes.'''

    @staticmethod
    def message_key(chat_id: int, message_id: int) -> str:
        return f'{chat_id}-{message_id}'

    @staticmethod
    def get_update(rs: Responder | None, /, *, public: bool) -> Update: ...

    @staticmethod
    def stage_media(payload: MediaPayload, /, *, caption: str | None) -> Awaitable[Message]: ...

    @staticmethod
    def stage_message(chat_id: int, message_id: int) -> Awaitable[Message]: ...


driver: Driver


def register(d: Driver):
    global driver
    driver = d
