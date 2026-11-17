import asyncio

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Protocol

from telegram import (
    InlineKeyboardMarkup,
    Message,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
    Update,
)
from telegram.constants import ChatAction

from .app import bot
from .env import log
from .tasks import create_task

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from .dispatch import Route
    from .message_responder import InlineMessageEditHandle, MessageEditHandle
    from .payload import MediaPayload, MediaPayloadWithInput

# A responder is a wrapped `Message` that enforces an edit-after-reply pattern.
# It takes care of default reply parameters, media payload, inline message adaptation,
# text capturing, caching for in-place editing (opt-in), and so on.

type ReplyMarkup = InlineKeyboardMarkup | ReplyKeyboardMarkup | ReplyKeyboardRemove

# The responder that captures replies and its buffer. A task inherits them from
# the task that started it, so the other tasks of the responder keep replying.
_capture: ContextVar[tuple[Responder, list[tuple[str, str | None]]] | None] = ContextVar(
    '_capture', default=None
)


class Responder(Protocol):
    __slots__ = ('_text',)

    def __init__(self):
        self._text: str | None = None

    def reply(
        self,
        text: str | None = None,
        parse_mode: str | None = None,
        reply_markup: ReplyMarkup | None = None,
        *,
        cached: bool = False,
        media: MediaPayload | None = None,
        disable_web_page_preview: bool | None = None,
        allow_not_modified: bool = False,
        quote: int | None = None,
    ) -> Awaitable[EditHandle]:
        '''`quote` is the id of another message of the chat that a new reply
        quotes in place of the wrapped one, which only a reply sent as a message
        of its own can do.'''
        ...

    def reply_cached(
        self,
        text: str | None = None,
        parse_mode: str | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
        *,
        media: MediaPayload | None = None,
        disable_web_page_preview: bool | None = None,
        allow_not_modified: bool = False,
    ) -> Awaitable[EditHandle]:
        return self.reply(
            text,
            parse_mode,
            reply_markup,
            cached=True,
            media=media,
            disable_web_page_preview=disable_web_page_preview,
            allow_not_modified=allow_not_modified,
        )

    def reply_copy(self, from_chat_id: int, message_id: int) -> Awaitable[EditHandle]: ...

    def reply_forward(self, from_chat_id: int, message_id: int) -> Awaitable[EditHandle]:
        '''
        Actually a forwarded message cannot have reply_parameters, but we provide
        this for convenience.
        '''
        ...

    def reply_chat_action(self, action: ChatAction) -> Awaitable[bool]: ...

    async def _keep_action(self, action: ChatAction):
        while True:
            if not await self.reply_chat_action(action):
                log.warning('reply_chat_action failed: %s', self)
                return
            await asyncio.sleep(4)

    @contextmanager
    def keep_chat_action(self, action: ChatAction):
        '''Re-send chat action every 4s so it stays visible during long operations.'''
        task = create_task(self._keep_action(action))
        try:
            yield
        finally:
            task.cancel()

    def takes_media(self, media: MediaPayload) -> bool:
        '''Whether a reply can carry `media`.'''
        return True

    def takes_video_note(self) -> bool:
        '''Whether the chat of the wrapped message takes a video note, which
        only a message of its own carries.'''
        return True

    def takes_rich(self) -> bool:
        '''Whether a reply can be a rich message.'''
        return False

    def reply_rich(
        self, text: str, *, html: bool = False, quote: int | None = None
    ) -> Awaitable[EditHandle]:
        '''Replies with a rich message of `text`, which is markdown, or HTML when
        `html` holds, where `quote` is as in `reply`. Only a responder that
        `takes_rich` does.'''
        raise TypeError(f'Cannot reply with a rich message: {self}')

    def takes_dice(self) -> bool:
        '''Whether a reply can be a dice.'''
        return False

    def reply_dice(self, emoji: str) -> Awaitable[EditHandle]:
        '''Replies with a dice of `emoji`, whose value Telegram rolls. Only a
        responder that `takes_dice` does.'''
        raise TypeError(f'Cannot reply with a dice: {self}')

    def takes_widget(self) -> bool:
        '''Whether a reply can be a widget.'''
        return False

    def reply_widget(
        self, html: str, data: str | None, caption: str | None, *, allow_queries: bool
    ) -> Awaitable[EditHandle]:
        '''Replies with a widget of `html` whose chat data is `data`, with
        `caption` below it, which only a responder that `takes_widget` does. A
        widget that `allow_queries` may send requests to the bot.'''
        raise TypeError(f'Cannot reply with a widget: {self}')

    def can_defer(self) -> bool:
        '''Whether `defer_until` can hold the replies back.'''
        return False

    def defer_until[T](self, coro: Awaitable[T]) -> Awaitable[T]:
        '''Holds the replies back until `coro` finishes and emits them at once,
        which only a responder that `can_defer` does.'''
        raise TypeError(f'Cannot defer: {self}')

    def get_message(self) -> Message | None:
        '''The incoming message, absent for a callback on an inline message and
        for a chosen inline result.'''
        ...

    def as_edit_handle(self) -> MessageEditHandle | InlineMessageEditHandle | None:
        return None

    def get_message_key(self) -> str: ...

    def get_text(self) -> str:
        if self._text is not None:
            return self._text
        if (msg := self.get_message()) is None:
            return ''
        return msg.text or msg.caption or ''

    def set_text(self, text: str) -> None:
        self._text = text

    def get_cmd(self) -> str:
        s = self.get_text()
        if not s.startswith('/'):
            return ''
        p = next((i for i, c in enumerate(s) if c.isspace()), len(s))
        cmd = s[1:p]
        q = cmd.find('@')
        if q != -1:
            if cmd[q + 1 :] != bot.username:
                # Omit commands for other bots.
                return ''
            cmd = cmd[:q]
        return cmd

    def get_arg(self) -> str:
        s = self.get_text()
        if not s.startswith('/'):
            return s.strip()
        p = next((i for i, c in enumerate(s) if c.isspace()), len(s))
        return s[p + 1 :].strip()

    def get_effective_arg(self, sep: str = ' ') -> str:
        s = self.get_arg()
        replied = msg.reply_to_message if (msg := self.get_message()) is not None else None
        t = replied is not None and (replied.text or replied.caption) or ''
        return f'{s}{sep}{t}' if s and t else (s or t)

    def get_route(self) -> Route | None:
        from .dispatch import commands

        if cmd := self.get_cmd():
            return commands.get(cmd)

    def dispatch_command(self) -> Awaitable | None:
        if (route := self.get_route()) is not None:
            return route(self)

    def dispatch_callback_query(self, data: str) -> Awaitable | None:
        from .dispatch import dispatch_callback

        return dispatch_callback(self, data)

    def dispatch_start(self) -> Awaitable | None:
        from .dispatch import dispatch_start

        return dispatch_start(self, self.get_arg())

    def extract[T](self, extractor: Callable[[Message], T | None]) -> T | None:
        if (msg := self.get_message()) is None:
            return None
        if (r := extractor(msg)) is not None:
            return r
        if (m := msg.reply_to_message) is not None:
            return extractor(m)

    async def extract_async[T](
        self, extractor: Callable[[Responder, Message], Awaitable[T | None]]
    ) -> T | None:
        if (msg := self.get_message()) is None:
            return None
        if (r := await extractor(self, msg)) is not None:
            return r
        if (m := msg.reply_to_message) is not None:
            return await extractor(self, m)

    @contextmanager
    def capture(
        self, buf: list[tuple[str, str | None]] | None = None
    ) -> Generator[list[tuple[str, str | None]]]:
        if buf is None:
            buf = []
        token = _capture.set((self, buf))
        try:
            yield buf
        finally:
            _capture.reset(token)

    def _capture_buf(self) -> list[tuple[str, str | None]] | None:
        if (capture := _capture.get()) is not None and capture[0] is self:
            return capture[1]

    def is_captured(self) -> bool:
        return self._capture_buf() is not None

    def _try_capture(self, text: str | None, parse_mode: str | None) -> bool:
        '''
        Note: Do not try to edit the reply if the reply is captured, or we will
        mess up the original reply of the capturing context (`/render`).

        Always ignore `cached` when this returns True.
        '''
        if (buf := self._capture_buf()) is not None:
            log.debug('_try_capture: %r %s', self, text)
            if text:
                buf.append((text, parse_mode))
            return True
        return False

    @staticmethod
    def create(update: Update) -> Responder | None:
        from .inline_responder import InlineResponder
        from .message_responder import MessageResponder

        if (
            msg := update.message
            or update.edited_message
            or update.channel_post
            or update.edited_channel_post
        ) is not None:
            return MessageResponder(msg)

        if (callback := update.callback_query) is not None:
            if isinstance(msg := callback.message, Message):
                return MessageResponder(msg)

            if mid := callback.inline_message_id:
                return InlineResponder(mid)

            return None

        if (chosen := update.chosen_inline_result) is not None:
            if mid := chosen.inline_message_id:
                return InlineResponder(mid)
            return None

        if (msg := update.guest_message) is not None:
            return InlineResponder(msg)

    def __repr__(self) -> str:
        return f'{type(self).__name__}({self.get_message()})'


class EditHandle(Protocol):
    __slots__ = ()

    def edit(
        self,
        text: str | None = None,
        parse_mode: str | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
        media: MediaPayloadWithInput | None = None,
        disable_web_page_preview: bool | None = None,
        allow_not_modified: bool = False,
    ) -> Awaitable[Message | bool]: ...

    def edit_text(
        self,
        text: str,
        parse_mode: str | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
        *,
        disable_web_page_preview: bool | None = None,
    ) -> Awaitable[Message | bool]: ...

    def edit_reply_markup(
        self, reply_markup: InlineKeyboardMarkup | None = None
    ) -> Awaitable[Message | bool]: ...

    def takes_rich(self) -> bool:
        '''Whether an edit can make the reply a rich message.'''
        return False

    def edit_rich(self, text: str, *, html: bool = False) -> Awaitable[None]:
        '''Replaces the reply with a rich message of `text`, which is markdown, or
        HTML when `html` holds, and logs an edit that changes nothing. Only a
        handle that `takes_rich` does.'''
        raise TypeError(f'Cannot edit into a rich message: {self}')

    def delete(self) -> Awaitable[bool]:
        '''Removes the reply, and returns False when Telegram keeps it, as it
        keeps every inline message.'''
        ...

    def edit_secs(self) -> float:
        '''The seconds to leave between two edits that run for long. Telegram
        limits a group to about 20 messages a minute, edits included, and
        documents no limit of an inline message.'''
        return 3

    def get_message_key(self) -> str | None:
        return None

    def get_message(self) -> Message | None:
        '''The message that this handle sent, as the Bot API returned it.'''
        return None

    def get_message_id(self) -> int | None:
        '''The id of the message of this reply in its chat, when the handle
        learns it.'''
        return None

    def as_responder(self) -> Responder | None:
        return None

    @staticmethod
    def from_message(message: Message) -> MessageEditHandle:
        from .message_responder import MessageEditHandle

        return MessageEditHandle(
            message.chat_id, message.message_id, as_caption=message.text is None, message=message
        )
