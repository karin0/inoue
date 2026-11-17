import asyncio

from contextlib import suppress
from typing import TYPE_CHECKING

from telegram.error import TelegramError

from .env import log
from .payload import payload_has_input
from .tasks import create_task

if TYPE_CHECKING:
    from .payload import MediaPayload
    from .responder import EditHandle, Responder

type Status = tuple[str, str | None]


class Progress:
    '''The status of a long task, as a reply that follows the latest text given
    to `set` with the pause between edits that its handle asks for. A quiet one
    shows no status.'''

    __slots__ = ('_rs', '_quiet', '_status', '_shown', '_handle', '_wake', '_stop', '_task')

    def __init__(self, rs: Responder, *, quiet: bool = False):
        self._rs = rs
        self._quiet = quiet
        self._status: Status | None = None
        self._shown: Status | None = None
        self._handle: EditHandle | None = None
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def set(self, text: str, parse_mode: str | None = None) -> None:
        if self._quiet or self._stop.is_set():
            return
        self._status = (text, parse_mode)
        self._wake.set()
        if self._task is None:
            self._task = create_task(self._run())

    async def _show(self) -> None:
        if (status := self._status) is None or status == self._shown:
            return
        try:
            if (handle := self._handle) is None:
                self._handle = await self._rs.reply_cached(*status)
            else:
                await handle.edit_text(*status)
        except TelegramError as e:
            log.warning('Progress: status not shown: %s: %s', type(e).__name__, e)
        else:
            self._shown = status

    async def _run(self) -> None:
        while not self._stop.is_set():
            await self._wake.wait()
            self._wake.clear()
            await self._show()
            secs = 3 if (handle := self._handle) is None else handle.edit_secs()
            with suppress(TimeoutError):
                async with asyncio.timeout(secs):
                    await self._stop.wait()

    async def _end(self) -> EditHandle | None:
        self._stop.set()
        self._wake.set()
        if self._task is not None:
            await self._task
        return self._handle

    async def close(self) -> None:
        '''Leaves the latest status as the reply.'''
        await self._end()
        await self._show()

    async def replace(
        self,
        text: str | None = None,
        parse_mode: str | None = None,
        *,
        media: MediaPayload | None = None,
    ) -> None:
        '''Puts the result of the task in place of the status, which shows its
        latest text while a media uploads. A media that no edit can carry
        becomes a reply of its own.'''
        await self._end()
        if media is not None:
            await self._show()
        if (handle := self._handle) is None:
            await self._rs.reply_cached(text, parse_mode, media=media)
        elif media is None or payload_has_input(media):
            await handle.edit(text, parse_mode, media=media)
        else:
            await self._rs.reply(text, parse_mode, media=media)
            await handle.delete()

    async def delete(self) -> None:
        '''Removes the status.'''
        if (handle := await self._end()) is not None:
            await handle.delete()
