from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol

from telegram import (
    InlineKeyboardMarkup,
    InlineQueryResultArticle,
    InputMessageContent,
    InputTextMessageContent,
    Message,
)
from telegram.constants import ChatAction, MessageLimit
from telegram.error import BadRequest, TelegramError

from . import env
from .app import bot
from .env import log
from .message_responder import InlineMessageEditHandle
from .payload import (
    CachedPayload,
    MediaPayload,
    MediaPayloadWithInput,
    StickerPayload,
    payload_has_input,
)
from .responder import EditHandle, ReplyMarkup, Responder
from .rich import edit_rich, rich_content, rich_text
from .text import escape, html_escape, rich_escape, shorten, truncate_text

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from .rich import RichBlocks


# The mode of a fragment that is the markdown of a rich message, and of the
# message that holds one. Every other mode is a parse mode.
RICH = 'rich'


class Emitter(Protocol):
    __slots__ = ()

    def get_message_key(self) -> str: ...
    def as_edit_handle(self) -> InlineMessageEditHandle | None: ...
    async def emit(self, rs: InlineResponder) -> bool: ...
    async def extract_media(self, payload: MediaPayload) -> MediaPayload | None: ...


class InlineResponder(Responder):
    '''Wraps a guest message or inline-callback query, producing an
    `inline_message_id` after it is answered and editing in place thereafter.

    Useful for guest messages, which present the UX semantics of normal messages
    on send but must be answered with an `InlineQueryResult`.
    '''

    __slots__ = (
        '_msg',
        '_fragments',
        '_reply_markup',
        '_disable_web_page_preview',
        '_cached_idx',
        '_media',
        '_blocks',
        '_emitter',
    )

    def __init__(self, source: Message | str) -> None:
        '''`source` is the guest message to answer or the inline message to edit.'''
        super().__init__()
        self._fragments: list[tuple[str, str | None]] = []
        self._reply_markup: InlineKeyboardMarkup | None = None
        self._disable_web_page_preview: bool | None = None
        self._cached_idx: int | None = None
        self._media: MediaPayload | None = None
        self._blocks: RichBlocks | None = None
        if isinstance(source, str):
            self._msg = None
            self._emitter: Emitter = InlineEmitter(source)
        else:
            self._msg = source
            self._emitter = GuestEmitter(source)

    def __repr__(self) -> str:
        return f'InlineResponder({self._msg!r}, {self._emitter!r})'

    def get_message(self) -> Message | None:
        return self._msg

    def get_message_key(self) -> str:
        return self._emitter.get_message_key()

    def as_edit_handle(self) -> InlineMessageEditHandle | None:
        return self._emitter.as_edit_handle()

    async def reply_chat_action(self, action: ChatAction) -> bool:
        log.debug('InlineResponder: ignored reply_chat_action: %s', action)
        return False

    @contextmanager
    def keep_chat_action(self, action: ChatAction):
        log.debug('InlineResponder: ignored keep_chat_action: %s', action)
        yield

    async def reply(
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
    ) -> InlineFragmentHandle:
        if quote is not None:
            log.debug('InlineResponder: ignored quote: %d', quote)
        self._check(text, parse_mode, media)
        if self._try_capture(text, parse_mode):
            cached = False

        if reply_markup is not None:
            if isinstance(reply_markup, InlineKeyboardMarkup):
                if self._reply_markup is not None:
                    log.warning(
                        'InlineResponder: overriding reply_markup: %s -> %s',
                        self._reply_markup,
                        reply_markup,
                    )
                self._reply_markup = reply_markup
            else:
                log.warning('InlineResponder: ignored non-inline reply_markup: %s', reply_markup)
                reply_markup = None

        if disable_web_page_preview is not None:
            self._disable_web_page_preview = disable_web_page_preview

        if media is not None:
            if self._media is not None:
                log.warning('InlineResponder: ignored extra media: %r', media)
                media = None
            else:
                self._media = await self._emitter.extract_media(media)

        idx = await self._put(
            (text or '', parse_mode if text else None),
            self._cached_idx if cached else None,
            emits=bool(text) or media is not None or reply_markup is not None,
            allow_not_modified=allow_not_modified,
        )
        if cached:
            self._cached_idx = idx

        return InlineFragmentHandle(self, idx)

    async def _put(
        self,
        frag: tuple[str, str | None],
        idx: int | None,
        *,
        emits: bool = True,
        allow_not_modified: bool = False,
    ) -> int:
        '''Writes `frag` at `idx`, or after the other fragments without one, emits
        the message when `emits` holds, and returns the index of `frag`.'''
        if idx is None:
            previous = None
            idx = len(self._fragments)
            log.debug('InlineResponder: new fragment %d: %s', idx, frag)
            self._fragments.append(frag)
        else:
            previous = self._fragments[idx]
            log.debug('InlineResponder: editing fragment %d: %s -> %s', idx, previous, frag)
            self._fragments[idx] = frag

        if emits:
            try:
                await self.emit(allow_not_modified=allow_not_modified)
            except TelegramError:
                # The fragments stay as they were, so the caller may reply again.
                if previous is None:
                    del self._fragments[idx]
                else:
                    self._fragments[idx] = previous
                raise
        return idx

    def _is_rich(self) -> bool:
        return any(m == RICH for _, m in self._fragments)

    def _check(self, text: str | None, parse_mode: str | None, media: MediaPayload | None):
        if self._blocks is not None:
            raise TypeError(f'A rich message of blocks takes nothing more: {self}')
        if self._is_rich() and (media is not None or text and parse_mode is not None):
            raise TypeError(f'A rich message takes neither a media nor a parse mode: {self}')
        # Telegram takes the text of such an edit, and the chat shows the sticker alone.
        if text and isinstance(self._media, StickerPayload):
            raise TypeError(f'A sticker takes no text: {self}')

    def takes_rich(self) -> bool:
        return (
            self._media is None
            and self._blocks is None
            and all(m in (None, RICH) for _, m in self._fragments)
        )

    def takes_rich_blocks(self) -> bool:
        # The message is the blocks alone, which a deferred answer would lose
        # the handle of.
        return (
            not self._fragments
            and self._media is None
            and self._blocks is None
            and not (isinstance(em := self._emitter, GuestEmitter) and em._deferred)
        )

    async def reply_rich_blocks(
        self, blocks: RichBlocks, *, quote: int | None = None
    ) -> InlineMessageEditHandle:
        if quote is not None:
            log.debug('InlineResponder: ignored quote: %d', quote)
        if not self.takes_rich_blocks():
            raise TypeError(f'Cannot reply with rich blocks: {self}')
        self._blocks = blocks
        try:
            await self.emit()
        except TelegramError:
            self._blocks = None
            raise
        # An answer that is not deferred leaves an inline message to edit.
        if not isinstance(em := self._emitter, InlineEmitter):
            raise TypeError(f'No inline message after the answer: {self}')
        return em.as_edit_handle()

    def _rich(self) -> str | RichBlocks | None:
        '''The content of the message when it is a rich message.'''
        if self._blocks is not None:
            return self._blocks
        text, parse_mode = self._collapse()
        return text if parse_mode == RICH else None

    async def reply_rich(
        self, text: str, *, html: bool = False, quote: int | None = None
    ) -> InlineFragmentHandle:
        if quote is not None:
            log.debug('InlineResponder: ignored quote: %d', quote)
        # The message joins its fragments as markdown.
        if html or not self.takes_rich():
            raise TypeError(f'Cannot reply with a rich message: {self}')
        return InlineFragmentHandle(self, await self._put((text, RICH), None))

    def _collapse(self) -> tuple[str, str | None]:
        return _collapse_fragments(self._fragments, self._media is None)

    async def emit(self, *, allow_not_modified: bool = False) -> bool:
        if not self._fragments and self._media is None and self._blocks is None:
            log.info('InlineResponder: nothing to emit')
            return True

        log.debug(
            'InlineResponder: emitting: %r %r %r %r',
            self._emitter,
            self._fragments,
            self._reply_markup,
            self._media,
        )
        if allow_not_modified:
            try:
                return await self._emitter.emit(self)
            except BadRequest as e:
                if 'Message is not modified' in str(e):
                    log.info('InlineResponder.emit: message unmodified')
                    return True
                raise
        return await self._emitter.emit(self)

    async def reply_copy(self, from_chat_id: int, message_id: int) -> InlineFragmentHandle:
        staged = await env.driver.stage_message(from_chat_id, message_id)
        text = staged.text_html or staged.caption_html or None
        return await self.reply(text, 'HTML', media=MediaPayload.extract(staged))

    def reply_forward(self, from_chat_id: int, message_id: int) -> Awaitable[InlineFragmentHandle]:
        return self.reply_copy(from_chat_id, message_id)

    def takes_media(self, media: MediaPayload) -> bool:
        # Only the answer to a guest message carries media without `InputMedia`,
        # and an edit shows a sticker as a photo.
        return (
            self._media is None
            and not self._is_rich()
            and (
                isinstance(self._emitter, GuestEmitter)
                or payload_has_input(media)
                or isinstance(media, StickerPayload)
            )
        )

    def takes_video_note(self) -> bool:
        return False

    def can_defer(self) -> bool:
        return isinstance(self._emitter, GuestEmitter) and not self._emitter._deferred

    def defer_until[T](self, coro: Awaitable[T]) -> Awaitable[T]:
        if not isinstance(em := self._emitter, GuestEmitter):
            raise TypeError(f'Cannot defer: {self}')
        log.info('InlineResponder: deferred: %s', self)
        em._deferred = True
        return self._flush_after(coro)

    async def _flush_after[T](self, coro: Awaitable[T]) -> T:
        try:
            return await coro
        finally:
            await self.flush()

    async def flush(self) -> bool | None:
        if isinstance(em := self._emitter, GuestEmitter):
            em._deferred = False
            if em._dirty:
                return await em.emit(self)


class InlineEmitter(Emitter):
    __slots__ = ('_inline_message_id',)

    def __init__(self, inline_message_id: str) -> None:
        self._inline_message_id = inline_message_id

    def __repr__(self) -> str:
        return f'InlineResponder({self._inline_message_id!r})'

    def get_message_key(self) -> str:
        return self._inline_message_id

    def as_edit_handle(self) -> InlineMessageEditHandle:
        return InlineMessageEditHandle(self._inline_message_id)

    async def extract_media(self, payload: MediaPayload) -> MediaPayloadWithInput | None:
        if (media := await payload.with_input()) is None:
            raise TypeError(
                f'No InputMedia for an inline message that exists, so a guest answer '
                f'must be deferred until the media is ready: {payload!r}'
            )
        # An edit of an inline message takes no upload.
        if (staged := await media.as_cached()) is not None and payload_has_input(staged):
            log.debug('InlineEmitter: media: %s', staged)
            return staged
        return None

    async def emit(self, rs: InlineResponder) -> bool:
        mid = self._inline_message_id
        log.info('InlineEmitter: editing inline message: %s', mid)
        handle = InlineMessageEditHandle(mid)
        if (rich := rs._rich()) is not None:
            await edit_rich(None, None, mid, rich, html=False, reply_markup=rs._reply_markup)
            return True
        text, parse_mode = rs._collapse()
        if (media := rs._media) is not None and not payload_has_input(media):
            # The first answer to a guest message carried this media, which no
            # edit can carry again.
            media = None
        return await handle.edit(
            text or None,
            parse_mode,
            rs._reply_markup,
            media=media,
            disable_web_page_preview=rs._disable_web_page_preview,
        )


class GuestEmitter(Emitter):
    __slots__ = ('_deferred', '_dirty', '_msg')

    def __init__(self, msg: Message) -> None:
        self._deferred = False
        self._dirty = False
        self._msg = msg

    def __repr__(self) -> str:
        return f'GuestResponder(deferred={self._deferred}, dirty={self._dirty})'

    def get_message_key(self) -> str:
        return env.driver.message_key(self._msg.chat_id, self._msg.message_id)

    def as_edit_handle(self) -> None:
        return None

    async def extract_media(self, payload: MediaPayload) -> CachedPayload | None:
        if (media := await payload.as_cached()) is not None:
            log.debug('GuestEmitter: staged media: %s', media)
            return media

    async def emit(self, rs: InlineResponder) -> bool:
        if self._deferred:
            log.info('GuestEmitter: emitting deferred: %s', self)
            self._dirty = True
            return True

        text, parse_mode = rs._collapse()
        if (media := rs._media) is not None and (media := await media.as_cached()) is not None:
            result = media.as_inline_result(text or None, parse_mode, rs._reply_markup)
        else:
            rich = rs._rich()
            content: InputMessageContent = (
                InputTextMessageContent(
                    text,
                    parse_mode=parse_mode,
                    disable_web_page_preview=rs._disable_web_page_preview,
                )
                if rich is None
                else rich_content(rich)
            )
            result = InlineQueryResultArticle(
                id='noop',
                title=shorten(text if rich is None else rich_text(rich)) or 'Text',
                input_message_content=content,
                reply_markup=rs._reply_markup,
            )
        log.debug('GuestEmitter: emitting inline result: %s', result)

        if (gid := self._msg.guest_query_id) is None:
            raise ValueError('No guest_query_id in message: %s', self._msg)
        r = await bot.answer_guest_query(gid, result)

        log.info('GuestEmitter: emitted inline message: %s', r)
        rs._emitter = InlineEmitter(r.inline_message_id)
        return True


def _collapse_fragments(
    fragments: list[tuple[str, str | None]], is_text_only: bool
) -> tuple[str, str | None]:
    modes = {p for _, p in fragments}
    if RICH in modes:
        # Telegram cuts an overlong rich message itself.
        return '\n\n'.join(t if m == RICH else rich_escape(t) for t, m in fragments if t), RICH
    marked = modes - {None}
    if len(marked) == 1 and None in modes:
        parse_mode = marked.pop()
        escaper = html_escape if parse_mode == 'HTML' else escape
        return '\n\n'.join(escaper(t) if m is None else t for t, m in fragments if t), parse_mode
    text = '\n\n'.join(t for t, _ in fragments if t)
    if len(modes) == 1 and (parse_mode := modes.pop()) is not None:
        return text, parse_mode
    # Plain text, or Markdown and HTML mixed into plain text, is cut to its limit,
    # where cutting marked-up text could break its markup.
    limit = MessageLimit.MAX_TEXT_LENGTH if is_text_only else MessageLimit.CAPTION_LENGTH
    return truncate_text(text, limit), None


class InlineFragmentHandle(EditHandle):
    __slots__ = ('_rs', '_idx')

    def __init__(self, rs: InlineResponder, idx: int):
        self._rs = rs
        self._idx = idx

    async def edit(
        self,
        text: str | None = None,
        parse_mode: str | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
        media: MediaPayloadWithInput | None = None,
        disable_web_page_preview: bool | None = None,
        allow_not_modified: bool = False,
    ) -> Message | bool:
        r = self._rs
        r._check(text, parse_mode, media)
        # The text of an edit with media is the caption, which may be empty.
        if text or media is not None:
            r._fragments[self._idx] = (text or '', parse_mode if text else None)
        if reply_markup is not None:
            r._reply_markup = reply_markup
        if disable_web_page_preview is not None:
            r._disable_web_page_preview = disable_web_page_preview
        if media is not None:
            # This overrides the media for the entire inline message.
            r._media = await r._emitter.extract_media(media)
        return await r.emit(allow_not_modified=allow_not_modified)

    def edit_text(
        self,
        text: str,
        parse_mode: str | None = None,
        reply_markup: InlineKeyboardMarkup | None = None,
        *,
        disable_web_page_preview: bool | None = None,
    ) -> Awaitable[Message | bool]:
        r = self._rs
        r._check(text, parse_mode, None)
        r._fragments[self._idx] = (text, parse_mode)
        if reply_markup is not None:
            r._reply_markup = reply_markup
        if disable_web_page_preview is not None:
            r._disable_web_page_preview = disable_web_page_preview
        return r.emit()

    async def edit_reply_markup(
        self, reply_markup: InlineKeyboardMarkup | None = None
    ) -> Message | bool:
        r = self._rs
        if reply_markup is not None:
            r._reply_markup = reply_markup
            return await r.emit()
        if r._reply_markup is not None:
            r._reply_markup = None
            return await r.emit()
        return True

    async def delete(self) -> bool:
        r = self._rs
        # The inline message keeps the fragment when it holds nothing else.
        if r._media is None and not any(
            t for i, (t, _) in enumerate(r._fragments) if i != self._idx
        ):
            return False
        r._fragments[self._idx] = ('', None)
        return await r.emit()

    def get_message_key(self) -> str:
        return self._rs.get_message_key()

    def get_message_id(self) -> int | None:
        # A guest message has no answer yet while its reply is deferred.
        return None if (h := self._rs.as_edit_handle()) is None else h.get_message_id()

    def as_responder(self) -> InlineResponder:
        return self._rs
