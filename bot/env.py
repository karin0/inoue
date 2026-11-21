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

    def drain(self) -> Awaitable[None]:
        '''Starts no work from now on, and returns once the work that runs has
        ended, while updates still arrive.'''
        ...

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


class MemoryDriver(Driver):
    '''A driver for a program that uses the bot without a deployment, such as a
    script that tries `bot/` or the Bot API. It keeps the state of `bot/` in
    memory, and refuses to stage media or answer updates, which take the chats
    of a deployment.'''

    __slots__ = ('_store',)

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def __setitem__(self, key: str, value: str) -> None:
        self._store[key] = value

    def __getitem__(self, key: str) -> str:
        return self._store[key]

    def get(self, key: str) -> str | None:
        return self._store.get(key)

    def discard(self, key: str) -> None:
        self._store.pop(key, None)

    async def post_init(self) -> None:
        pass

    async def drain(self) -> None:
        pass

    async def post_stop(self) -> None:
        pass

    @staticmethod
    def on_error(e: Exception | None) -> None:
        log.error('Error: %r', e, exc_info=e)

    @staticmethod
    def on_sent(message: Message, /) -> None:
        pass

    @staticmethod
    def on_deleted(chat_id: int, message_id: int, /) -> None:
        pass

    @staticmethod
    def get_update(rs: Responder | None, /, *, public: bool) -> Update:
        raise NotImplementedError

    @staticmethod
    def stage_media(payload: MediaPayload, /, *, caption: str | None) -> Awaitable[Message]:
        raise NotImplementedError

    @staticmethod
    def stage_message(chat_id: int, message_id: int) -> Awaitable[Message]:
        raise NotImplementedError


driver: Driver


def register(d: Driver):
    global driver
    driver = d
