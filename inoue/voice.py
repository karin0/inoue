import asyncio
import math
import os

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

from telegram import Audio, Document, Message, Video, Voice
from telegram.constants import ChatAction

from bot import (
    EditHandle,
    MessageArg,
    Responder,
    VoicePayload,
    command,
    create_task,
    escape,
)
from bot.inline_responder import InlineResponder

from .ctx import get_context
from .ffmpeg import encode_voice
from .log import log
from .voice_args import VoiceArgs, parse_voice_args
from .ytdlp import Output, extract_url, run_ytdlp

if TYPE_CHECKING:
    from collections.abc import Awaitable

VOICE_ASSETS_DIR = 'assets/voice'

type Media = Document | Audio | Video | Voice
type Source = tuple[Media | Output, float | timedelta]


# https://github.com/yagop/node-telegram-bot-api/issues/544
# https://openclaw.turtleand.com/topics/telegram-voice-speed-control/
async def convert_voice(
    rs: Responder,
    attachment: Media | Output,
    raw_duration: timedelta | float,
    args: VoiceArgs,
    quality: bool,
) -> None:
    bitrate_k, start_time, end_time = args.bitrate_k, args.start_time, args.end_time
    speed, drum = args.speed, args.drum
    log.info('Attachment: %s', attachment)

    duration = raw_duration.total_seconds() if isinstance(raw_duration, timedelta) else raw_duration

    if isinstance(attachment, Output):
        # Path to an external file.
        file_name = os.path.basename(attachment.path)
        file_size = attachment.size
    else:
        file_name = attachment.file_name if not isinstance(attachment, Voice) else None
        file_size = attachment.file_size

    attrs = []
    if file_size:
        attrs.append(f'{file_size} bytes')
    if duration > 0:
        attrs.append(f'{duration} s')
    if start_time is not None or end_time is not None:
        attrs.append(f'crop:{start_time or 0}-{end_time or ""}')
    if bitrate_k > 0:
        attrs.append(f'{bitrate_k}k')
    if quality:
        attrs.append('quality')
    if drum:
        attrs.append('drum')
    if speed != 1:
        attrs.append(f'speed={speed}')

    attrs = ', '.join(attrs)
    log.info('Processing: %s (%s)', file_name, attrs)

    if file_name:
        info = rf'Processing: `{escape(file_name)}` \({escape(attrs)}\)'
    else:
        info = rf'Processing: _Untitled_ \({escape(attrs)}\)'

    if args.quiet:
        queue = None

        def report(idx: int, text: str):
            log.debug('Status %s: %s', idx, text)

    else:
        queue = asyncio.Queue()
        status: EditHandle | None = None
        settings: list[str | None] = [info]

        async def _refresh():
            nonlocal status

            text = '\n'.join(s for s in settings if s) if settings else info

            # This needs to be serialized with a queue.
            if status is None:
                status = await rs.reply_cached(text, 'MarkdownV2')
            else:
                await status.edit_text(text, 'MarkdownV2')

        async def worker():
            while True:
                r = await queue.get()
                if r is None:
                    return

                log.debug('Refreshing status: %s, %s', queue.qsize(), len(settings))
                await _refresh()

        def report(idx: int, text: str):
            idx += 1
            while len(settings) <= idx:
                settings.append(None)

            log.debug('Settings %s: %s -> %s', idx, settings[idx], text)
            settings[idx] = text

            if queue.empty():
                queue.put_nowait(True)

        # Report initial status before downloading the file.
        queue.put_nowait(True)
        create_task(worker())

    if isinstance(attachment, Output):
        log.debug('Using external file: %s', attachment)
        file_path = attachment.path
    else:
        file = await attachment.get_file()
        log.debug('File: %s', file)

        # https://github.com/aiogram/telegram-bot-api/issues/30
        file_path = file.file_path
        if file_path and os.path.isfile(file_path):
            log.debug('Using local file: %s', file_path)
        else:
            from pathvalidate import sanitize_filename

            if file_name := (file_name or file_path):
                base, ext = os.path.splitext(file_name)
                file_name = f'{base} [{file.file_unique_id}]{ext}'
            else:
                file_name = file.file_unique_id

            os.makedirs(VOICE_ASSETS_DIR, exist_ok=True)
            dst = os.path.join(VOICE_ASSETS_DIR, sanitize_filename(file_name))
            src = await file.download_to_drive(custom_path=dst)
            file_path = str(src)

    log.info('Encoding voice from %s', file_path)
    try:
        r = await encode_voice(
            file_path,
            report,
            duration,
            bitrate_k,
            quality,
            start_time,
            end_time,
            speed=speed,
            drum=drum,
        )
        report(4, f'Encoded into {len(r.data)} bytes at {r.bitrate_k} kbps in {r.iterations} iters')
    finally:
        if queue is not None:
            queue.put_nowait(None)
    await rs.reply(media=VoicePayload(r.data, math.ceil(r.duration) if r.duration >= 0 else None))


def voice_media(msg: Message) -> Source | None:
    '''The audio or video of `msg` with its duration, which a document leaves
    unknown. An animation has no sound, although the Bot API sets `document` on
    it as well.'''
    if msg.animation is not None:
        return None
    if (media := msg.document) is not None:
        mime = media.mime_type
        log.debug('voice: document mime: %s', mime)
        if mime and (mime.startswith(('audio', 'video'))):
            return media, 0
    elif (media := msg.audio or msg.video or msg.voice) is not None:
        return media, media.duration


@dataclass(frozen=True, slots=True)
class VoiceRequest:
    source: Source | str
    args: VoiceArgs


def convert(rs: Responder, req: VoiceRequest) -> Awaitable[None]:
    # No `InputMediaVoice` exists, so the voice cannot be edited onto an inline
    # message, and a guest message waits to send the voice alone once it is ready.
    if isinstance(rs, InlineResponder) and rs.can_defer():
        return rs.defer_until(_convert(rs, req, finish=False))
    return _convert(rs, req, finish=True)


async def _convert(rs: Responder, req: VoiceRequest, *, finish: bool):
    with rs.keep_chat_action(ChatAction.RECORD_VOICE):
        if isinstance(source := req.source, str):
            output = await run_ytdlp(source, audio_only=True)
            if finish:
                create_task(output.finish(rs, audio_only=True))
            source = output, output.duration

        await convert_voice(rs, *source, req.args, req.args.quality(get_context().sender_is_host()))


@command(public=True)
async def handle_voice(rs: Responder, arg: MessageArg):
    source: Source | str | None = rs.extract(voice_media)
    if source is None and (parsed := extract_url(arg)) is not None:
        source, arg = parsed
    if source is None or (args := parse_voice_args(arg)) is None:
        return await rs.reply_cached(
            r'Send or reply to a media message with `/voice [q]`, or use `/voice <url>`\.',
            'MarkdownV2',
        )
    await convert(rs, VoiceRequest(source, args))
