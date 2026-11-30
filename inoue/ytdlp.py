import asyncio
import json
import math
import os
import re
import string
import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from telegram import (
    Audio,
    Document,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Message,
    SwitchInlineQueryChosenChat,
    Video,
)
from telegram.constants import ChatAction

from bot import (
    UPLOAD_LIMIT,
    AudioPayload,
    CachedPayload,
    DocumentPayload,
    EditHandle,
    MediaPayload,
    Progress,
    Responder,
    VideoPayload,
    VoicePayload,
    app,
    command,
    create_task,
    disabled_button,
)

from .ctx import get_context
from .ffmpeg import (
    VIDEO_NOTE_MAX_DURATION,
    VIDEO_NOTE_SIDE,
    EncodedVoice,
    encode_video_note,
    encode_voice,
)
from .log import is_debug, log
from .render_context import LRUDict
from .voice_args import VOICE, VoiceArgs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from yt_dlp import YoutubeDL
    from yt_dlp.postprocessor.common import PostProcessor

REG_URL = re.compile(
    r'(?:(?:https?|voice)://|(www\.))([-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*))'
)

CANONICAL_KEEP_QUERY = frozenset(('v', 'list', 't', 'index', 'p'))


def canonicalize_url(url: str) -> str:
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    u = urlparse(url)
    qs = [
        (k, v) for k, v in parse_qsl(u.query) if k in CANONICAL_KEEP_QUERY and (k, v) != ('p', '1')
    ]
    qs.sort()
    return urlunparse(u._replace(query=urlencode(qs), fragment='', scheme='https')).rstrip('#/?')


def matched_url(m: re.Match) -> str:
    url = ''.join(s for s in m.groups() if s is not None)
    return canonicalize_url('https://' + url)


def truncate(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + '...'


BASE58_CHARS = frozenset(string.ascii_letters + string.digits) - frozenset('0OIl')
YT_CHARS = frozenset(string.ascii_letters + string.digits + '-_')


def restore_url(s: str) -> str | None:
    '''The URL of a bare video ID. A YouTube ID must mix cases and an av number must
    have five digits, so a word such as `information` or a codec such as `av1` is
    no ID.'''
    # Bilibili tells the cases apart only after the prefix of an ID.
    if len(s) > 6 and s[:2].lower() == 'av' and s[2] != '0' and s[2:].isdigit():
        return 'https://www.bilibili.com/video/av' + s[2:]

    if len(s) == 12 and s[:3].upper() == 'BV1' and all(c in BASE58_CHARS for c in s[3:]):
        return 'https://www.bilibili.com/video/BV' + s[2:]

    if (
        len(s := s.rstrip('=')) == 11
        and all(c in YT_CHARS for c in s)
        and any(c.isupper() for c in s)
        and any(c.islower() for c in s)
    ):
        return 'https://www.youtube.com/watch?v=' + s


@dataclass(frozen=True, slots=True)
class VideoRequest:
    '''A request for the video of `url`, whose download shows no status when
    `silent` holds.'''

    url: str
    silent: bool = False


def extract_url(text: str) -> tuple[str, str] | None:
    if not (parts := text.split(None, 1)):
        return None

    if (url := restore_url(parts[0])) is not None:
        return url, parts[1] if len(parts) > 1 else ''

    def repl(m: re.Match) -> str:
        nonlocal url
        url = matched_url(m)
        if m.string[m.start()] == 'v':
            return VOICE
        return ''

    left = REG_URL.sub(repl, text.strip(), count=1)
    if url is not None:
        return url, left.strip()


def command_link(rs: Responder) -> tuple[str, str] | None:
    '''The URL of the command's argument, or else of the replied message, with the
    words of the command beside it, since a replied message is free text.'''
    if (parsed := extract_url(rs.get_effective_arg())) is None:
        return None
    own = rs.get_arg()
    return parsed[0], own if (parsed := extract_url(own)) is None else parsed[1]


MAX_FILE_SIZE = min(UPLOAD_LIMIT, 100 << 20)
# Merging streams into mp4 adds up to 2% to their total size.
MAX_MERGE_SIZE = MAX_FILE_SIZE * 97 // 100
ASSETS_DIR = 'assets/yt'
OUTTMPL = os.path.join(ASSETS_DIR, '%(title).120B [%(id)s].%(ext)s')
COOKIE_FILE = os.environ.get('YT_DLP_COOKIE_FILE')
# The word after a URL that turns the status of its download off.
SILENT = 's'

# Bilibili assigns each stream to one of its hosts, some of which can be slow from
# a given network, and every such host accepts the URL signed for another.
BILIBILI_HOST = os.environ.get('BILIBILI_CDN_HOST')
BILIBILI_HOSTS = re.compile(r'upos-[\w-]+\.(?:bilivideo\.com|akamaized\.net)')

# The thumbnail should be in JPEG format and less than 200 kB in size.
# A thumbnail's width and height should not exceed 320.
THUMB_MAX_BYTES = 200 << 10
THUMB_MAX_SIDE = 320
THUMB_QUALITY_STEPS = (90, 80, 70, 60, 50, 40, 30)
THUMB_SCALE_STEPS = (1.0, 0.85, 0.7, 0.55, 0.4)

# max_workers=1 to serialize yt-dlp invocations.
_executor = ThreadPoolExecutor(max_workers=1)
# The downloads that run or wait, counted on the event loop.
_pending = 0
_instances: list[YoutubeDL | None] = [None, None]

# For passing inline query results.
_media_cache: LRUDict[str, CachedPayload] = LRUDict()
_voice_cache: LRUDict[tuple[str, VoiceArgs], tuple[CachedPayload, str]] = LRUDict()

type Media = Video | Audio | Document
type Report = Callable[[str], None]
MEDIA_TYPES = (Video, Audio, Document)


def _prepare_thumbnail(data: bytes) -> bytes | None:
    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as src:
            base = src.convert('RGB')
    except Exception as e:
        log.exception('Failed to decode thumbnail image: %s', e)
        return None

    resample = Image.Resampling.LANCZOS
    base.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE), resample=resample)

    for scale in THUMB_SCALE_STEPS:
        img = base.copy()
        if scale < 1:
            new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            img = img.resize(new_size, resample=resample)

        for quality in THUMB_QUALITY_STEPS:
            out = BytesIO()
            img.save(out, format='JPEG', optimize=True, quality=quality)

            if len(candidate := out.getvalue()) <= THUMB_MAX_BYTES:
                log.info('Thumbnailed into %d bytes (s=%.2f, q=%d)', len(candidate), scale, quality)
                return candidate

    log.warning('Thumbnail too large: %d bytes', len(data))
    return data


def _get_download_path(info: dict[str, Any]) -> str:
    for item in info.get('requested_downloads') or ():
        if path := item.get('filepath'):
            return path
    if path := info.get('_filename'):
        return path
    # yt-dlp skips a stream larger than max_filesize without raising.
    raise ValueError(f'No file downloaded, likely larger than {MAX_FILE_SIZE} bytes')


def _get_thumbnail_path(info: dict[str, Any]) -> str | None:
    for thumb in reversed(info.get('thumbnails') or ()):
        log.debug('try thumb: %s', thumb)
        if (path := thumb.get('filepath')) and os.path.isfile(path):
            return path


def media_duration(duration: float) -> int | None:
    return math.ceil(duration) if duration > 0 else None


class Output:
    __slots__ = ('info', 'path', 'size', 'duration', 'thumbnail_path')

    def __init__(self, info: dict[str, Any]):
        self.info = info
        self.path = path = _get_download_path(info)

        self.size = size = os.path.getsize(path)
        if size > MAX_FILE_SIZE:
            raise ValueError(f'File too large ({size} > {MAX_FILE_SIZE} bytes)')

        self.duration = float(info.get('duration') or 0)
        self.thumbnail_path = _get_thumbnail_path(info)
        log.info(
            'ytdlp: %s / %s bytes / %s secs / %s', path, size, self.duration, self.thumbnail_path
        )

    def __repr__(self) -> str:
        return f'<ytdlp.Output: {self.path}, {self.duration}, {self.thumbnail_path}>'

    def _get(self, key: str) -> str | None:
        if (val := self.info.get(key)) is not None:
            return str(val).strip()

    @property
    def title(self) -> str | None:
        return self._get('title') or self._get('id')

    @property
    def performer(self) -> str | None:
        return self._get('uploader') or self._get('channel') or self._get('creator')

    @property
    def url(self) -> str | None:
        url = self.info.get('webpage_url')
        return url and canonicalize_url(url)

    def _thumbnail(self) -> tuple[bytes | None, bytes | None]:
        if not self.thumbnail_path:
            return None, None

        raw, thumb = None, None
        try:
            with open(self.thumbnail_path, 'rb') as fp:
                raw = fp.read()
            thumb = _prepare_thumbnail(raw)
        except Exception as e:
            log.exception('Failed to thumbnail: %s: %s', self.thumbnail_path, e)

        return raw, thumb

    def get_name(self) -> str:
        title = self.title
        performer = self.performer
        if title:
            if performer:
                return f'{title} - {performer}'
            return title
        return os.path.basename(self.path)

    def payload(self, audio_only: bool) -> MediaPayload[Path]:
        path = Path(self.path)
        title = self.title
        performer = self.performer

        if title:
            ext = path.suffix.lower()
            name = f'{title} - {performer}{ext}' if performer else f'{title}{ext}'
        else:
            name = path.name

        name = truncate(name, 64)
        duration = media_duration(self.duration)

        raw_thumbnail, thumbnail = self._thumbnail()

        log.info(
            'finish: %s %s thumb=%s/%s',
            name,
            duration,
            raw_thumbnail and len(raw_thumbnail),
            thumbnail and len(thumbnail),
        )

        if audio_only:
            return AudioPayload(
                path,
                duration=duration,
                filename=name,
                title=title,
                performer=truncate(performer, 64) if performer else None,
                thumbnail=thumbnail,
            )
        return VideoPayload(
            path, duration=duration, filename=name, thumbnail=thumbnail, cover=raw_thumbnail
        )

    async def finish(
        self, rs: Responder, *, audio_only: bool = False, caption: str | None = None
    ) -> EditHandle | None:
        return await rs.reply(caption, media=self.payload(audio_only))

    async def finish_video_note(self, msg: Message) -> Message:
        dst = await encode_video_note(self.path, self.duration)

        duration = media_duration(self.duration)
        if duration is not None:
            duration = min(duration, VIDEO_NOTE_MAX_DURATION)

        _, thumbnail = self._thumbnail()

        with open(dst, 'rb') as fp:
            # A video note is no MediaPayload, since Telegram has neither an InputMedia
            # nor an InlineQueryResult for it.
            return await msg.reply_video_note(
                fp,
                duration=duration,
                length=VIDEO_NOTE_SIDE,
                thumbnail=thumbnail,
                do_quote=True,
                allow_sending_without_reply=True,
            )


def _rehosting(host: str) -> PostProcessor:
    from urllib.parse import urlsplit, urlunsplit

    from yt_dlp.postprocessor.common import PostProcessor

    class Rehost(PostProcessor):
        def run(self, information):
            for f in cast(list[dict[str, Any]], information.get('formats') or ()):
                url = urlsplit(f['url'])
                if BILIBILI_HOSTS.fullmatch(url.netloc):
                    f['url'] = urlunsplit(url._replace(netloc=host))
            return [], information

    return Rehost()


# yt-dlp calls this after every block of a download, and `_backoff` before every
# retry, so a download ends within two socket timeouts of the bot stopping.
def _stop_with_app(_: object = None) -> None:
    from yt_dlp.utils import DownloadCancelled

    if not app.running:
        raise DownloadCancelled('the bot is stopping')


def _backoff(n: int) -> float:
    _stop_with_app()
    return min(2**n, 30)


def megabytes(size: float) -> str:
    return f'{size / (1 << 20):.1f} MB'


POSTPROCESSING = {'Merger': 'Merging', 'ExtractAudio': 'Converting', 'VideoConvertor': 'Converting'}


class Steps:
    '''Posts the step that one download is at, and the progress of a stream at
    most once a second.'''

    __slots__ = ('_post', '_streams', '_posted')

    def __init__(self, post: Report):
        self._post = post
        self._streams = 0
        self._posted = -math.inf

    def extracting(self) -> None:
        self._post('Extracting')

    def downloading(self, d: Mapping[str, Any]) -> None:
        if d['status'] == 'finished':
            self._streams += 1
            self._posted = -math.inf
            return
        if d['status'] != 'downloading' or (now := time.monotonic()) - self._posted < 1:
            return
        self._posted = now

        done = d.get('downloaded_bytes') or 0
        if total := d.get('total_bytes') or d.get('total_bytes_estimate'):
            text = f'{done * 100 // total}% of {megabytes(total)}'
        else:
            text = megabytes(done)
        if speed := d.get('speed'):
            text += f' at {megabytes(speed)}/s'
        self._post(f'Downloading stream {self._streams + 1}: {text}')

    def postprocessing(self, d: Mapping[str, Any]) -> None:
        if d['status'] == 'started' and (step := POSTPROCESSING.get(d['postprocessor'])):
            self._post(step)


# The steps of the running download, which the one thread of `_executor` sets.
_steps = Steps(lambda _: None)


def _on_progress(d: Mapping[str, Any]) -> None:
    _stop_with_app()
    _steps.downloading(d)


def _on_postprocess(d: Mapping[str, Any]) -> None:
    _steps.postprocessing(d)


def _size(f: dict[str, Any]) -> int:
    return f.get('filesize') or f.get('filesize_approx') or 0


def _pick_video(formats: Sequence[dict[str, Any]]) -> str:
    '''Return the format spec for the best video, with the best audio that still fits.

    `formats` is sorted worst first. Telegram-streamable containers come first, and an unfiltered
    spec comes last so that an oversized video raises an error.'''
    best_first = formats[::-1]
    videos = [f for f in best_first if f.get('vcodec') != 'none']
    audios = [f for f in best_first if f.get('vcodec') == 'none' and f.get('acodec') != 'none']

    def merged(vext: str | None, aext: str | None):
        for v in videos:
            if vext in (None, v['ext']):
                for a in audios:
                    if aext in (None, a['ext']) and _size(v) + _size(a) <= MAX_MERGE_SIZE:
                        yield f'{v['format_id']}+{a['format_id']}'

    def single(ext: str | None):
        for f in videos:
            if f.get('acodec') != 'none' and ext in (None, f['ext']) and _size(f) <= MAX_FILE_SIZE:
                yield f['format_id']

    candidates = chain(merged('mp4', 'm4a'), single('mp4'), merged(None, None), single(None))
    return next(candidates, 'bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b')


def _select_video(ctx: dict[str, Any]):
    return get_ytdlp(False).build_format_selector(_pick_video(ctx['formats']))(ctx)


def get_ytdlp(audio_only: bool) -> YoutubeDL:
    from yt_dlp import YoutubeDL

    if (ydl := _instances[audio_only]) is not None:
        return ydl

    os.makedirs(ASSETS_DIR, exist_ok=True)

    if audio_only:
        fits = f'[filesize<?{MAX_FILE_SIZE}][filesize_approx<?{MAX_FILE_SIZE}]'
        fmt: object = f'ba[ext=m4a]{fits}/ba{fits}/b{fits}/ba[ext=m4a]/ba/b'
        postprocessors = ({'key': 'FFmpegExtractAudio', 'preferredcodec': 'm4a'},)
    else:
        fmt = _select_video
        postprocessors = ({'key': 'FFmpegVideoConvertor', 'preferedformat': 'mp4'},)

    # Do not pass 'logger' here, or progress bars will break.
    opts = {
        'quiet': not is_debug,
        'noprogress': not is_debug,
        'verbose': is_debug,
        'noplaylist': True,
        'keepvideo': True,
        'restrictfilenames': False,
        'format': fmt,
        'postprocessors': postprocessors,
        'outtmpl': OUTTMPL,
        'writethumbnail': True,
        'max_filesize': MAX_FILE_SIZE,
        # The library defaults to no retries, unlike the CLI.
        'retries': 10,
        'fragment_retries': 10,
        'retry_sleep_functions': {'http': _backoff, 'fragment': _backoff},
        'progress_hooks': (_on_progress,),
        'postprocessor_hooks': (_on_postprocess,),
        # Bilibili's CDN answers a request without a Range header with HTTP 567.
        'http_chunk_size': 10 << 20,
        # Disable the extractors that accept any host to prevent SSRF.
        'allowed_extractors': ('default', '-generic', '-mediasite.*'),
    }

    if COOKIE_FILE:
        if os.path.exists(COOKIE_FILE):
            log.info('Using cookie file for yt-dlp: %s', COOKIE_FILE)
            opts['cookiefile'] = COOKIE_FILE
        else:
            log.error('Specified YT_DLP_COOKIE_FILE does not exist: %s', COOKIE_FILE)

    _instances[audio_only] = ydl = YoutubeDL(cast(Any, opts))
    if BILIBILI_HOST:
        ydl.add_post_processor(_rehosting(BILIBILI_HOST), when='pre_process')
    return ydl


# Serialized to avoid conflicts inside ASSETS_DIR and races on _instances,
# since _executor has max_workers=1.
def ytdlp_task(url: str, audio_only: bool, post: Report) -> Output:
    global _steps
    log.info('yt-dlp: invoking %s (audio_only=%s)', url, audio_only)
    _steps = Steps(post)
    _steps.extracting()
    info = get_ytdlp(audio_only).extract_info(url)

    if is_debug and info:

        def default(o):
            return f'<default: {type(o).__name__}: {o!r}>'

        with open('last_ytdlp_info.json', 'w', encoding='utf-8') as fp:
            json.dump(info, fp, ensure_ascii=False, indent=2, default=default)

    if not info:
        raise RuntimeError('yt-dlp returned no info')

    return Output(cast(dict[str, Any], info))


async def run_ytdlp(url: str, *, audio_only: bool = False, report: Report | None = None) -> Output:
    '''Downloads `url` after the downloads that wait, and passes each step and
    the progress of each stream to `report` on the event loop.'''
    global _pending
    loop = asyncio.get_running_loop()

    def post(text: str) -> None:
        if report is not None:
            loop.call_soon_threadsafe(report, text)

    if report is not None:
        report('Queued' if _pending else 'Extracting')
    _pending += 1
    try:
        return await loop.run_in_executor(_executor, ytdlp_task, url, audio_only, post)
    finally:
        _pending -= 1


async def _handle_yt(
    rs: Responder,
    cmd: str,
    action: ChatAction,
    *,
    audio_only: bool = False,
    video_note_to: Message | None = None,
):
    if (link := command_link(rs)) is None:
        await rs.reply_cached(f'Usage: {cmd} <url> [{SILENT}]')
        return
    url, words = link
    await download(
        rs,
        url,
        action,
        audio_only=audio_only,
        video_note_to=video_note_to,
        quiet=SILENT in words.split(),
    )


async def download(
    rs: Responder,
    url: str,
    action: ChatAction = ChatAction.RECORD_VIDEO,
    *,
    audio_only: bool = False,
    video_note_to: Message | None = None,
    quiet: bool = False,
):
    '''Replies with the media of `url`, in place of a status that follows the
    download unless `quiet` holds or the reply is captured as text.'''
    progress = Progress(rs, quiet=quiet or rs.is_captured())
    with rs.keep_chat_action(action):
        try:
            output = await run_ytdlp(url, audio_only=audio_only, report=progress.set)
            if video_note_to is not None:
                progress.set('Encoding')
                await output.finish_video_note(video_note_to)
                await progress.delete()
            else:
                progress.set(f'Uploading {megabytes(output.size)}')
                await progress.replace(media=output.payload(audio_only))
        except Exception as e:
            log.exception('ytdlp failed for %s', url)
            await progress.replace(truncate(f'Download failed: {type(e).__name__}: {e}', 500))


@command(public=True)
def handle_yt(rs: Responder):
    '''Downloads a video from a link'''
    return _handle_yt(rs, '/yt', ChatAction.RECORD_VIDEO)


@command(public=True)
def handle_yta(rs: Responder):
    '''Downloads a video from a link as audio'''
    return _handle_yt(rs, '/yta', ChatAction.RECORD_VOICE, audio_only=True)


@command(public=True)
def handle_ytn(rs: Responder, msg: Message):
    '''Downloads a video from a link as a video note'''
    if not rs.takes_video_note():
        return rs.reply_cached('A video note cannot be sent in guest mode. Use /yt for the video.')
    return _handle_yt(rs, '/ytn', ChatAction.RECORD_VIDEO_NOTE, video_note_to=msg)


LABEL = {'video': '📹 Video', 'audio': '🎵 Audio', 'voice': '🎤 Voice', 'document': '📄 File'}


def _article(kind: str, url: str, text: str) -> InlineQueryResultArticle:
    return InlineQueryResultArticle(
        id='yt_' + kind,
        title=LABEL[kind],
        input_message_content=InputTextMessageContent(url),
        reply_markup=InlineKeyboardMarkup.from_button(disabled_button(text)),
    )


def handle_yt_inline_query(query: InlineQuery, url: str, voice: VoiceArgs | None, quiet: bool):
    '''Answers with the media of `url` and the downloads that are not cached yet, or
    with its voice alone when `voice` holds the parameters of a request for it.'''
    log.info('handle_yt_inline_query: %s / %s', url, voice)
    caption = None if quiet else url

    results = []
    cached_time = 0

    if (cached := _voice_cache.get((url, voice or VoiceArgs()))) is not None:
        payload, title = cached
        results.append(
            payload.as_inline_result(caption, id='noop_voice', title='🎤 Voice: ' + title)
        )
        cached_time = None
    if voice is not None:
        if cached is None:
            results.append(_article('voice', url, '🎤 Encoding voice...'))
        return query.answer(results, cache_time=cached_time)

    if (payload := _media_cache.get(url)) is not None:
        hit_ty = type(payload)
        if hit_ty not in (VideoPayload, AudioPayload, DocumentPayload):
            raise RuntimeError(f'Bad media in cache: {payload}')

        file_name = cast(Media, payload.content).file_name
        title = f'{LABEL[hit_ty.KIND]}: {file_name or url}'
        results.append(payload.as_inline_result(caption, title=title))
        cached_time = None
    else:
        hit_ty = None

    if hit_ty is not VideoPayload:
        results.append(_article('video', url, '📹 Downloading video...'))

    if hit_ty is not AudioPayload:
        results.append(_article('audio', url, '🎵 Downloading audio...'))

    if cached is None:
        results.append(_article('voice', url, '🎤 Encoding voice...'))

    return query.answer(results, cache_time=cached_time)


async def _finish_voice(
    output: Output, result: EncodedVoice, url: str, args: VoiceArgs
) -> InlineKeyboardMarkup | None:
    duration, data, bitrate, _ = result
    duration = media_duration(duration)

    if (cached := await VoicePayload(data, duration).stage()) is None:
        return None

    _voice_cache[url, args] = (cached, output.get_name())
    log.info('Cached voice for %s %s: %s', url, args, cached)

    # The query asks for the voice alone, which `handle_yt_inline_query` finds in
    # the cache. `matched_url()` and `canonicalize_url()` ensure that the url
    # starts with 'https://'.
    query = f'{VOICE}://{url[8:]} {args}'.rstrip()

    row = (
        InlineKeyboardButton(
            f'✅ Send here ({bitrate} kbps)', switch_inline_query_current_chat=query
        ),
        InlineKeyboardButton(
            '🎤 Send to ...',
            switch_inline_query_chosen_chat=SwitchInlineQueryChosenChat(
                query,
                allow_user_chats=True,
                allow_bot_chats=True,
                allow_group_chats=True,
                allow_channel_chats=True,
            ),
        ),
    )
    return InlineKeyboardMarkup.from_row(row)


async def handle_yt_chosen_result(
    result_id: str, url: str, voice: VoiceArgs | None, quiet: bool, rs: Responder
):
    log.info('handle_yt_chosen_result: %s: %s / %s', result_id, url, voice)

    is_voice = result_id == 'yt_voice'
    audio_only = is_voice or result_id == 'yt_audio'
    args = voice or VoiceArgs()

    try:
        output = await run_ytdlp(url, audio_only=audio_only)
        url = output.url or url
        caption = None if quiet else url

        if is_voice:
            quality = args.quality(get_context().sender_is_host())

            async def worker():
                nonlocal caption
                result = await encode_voice(
                    output.path,
                    lambda *_: None,
                    output.duration,
                    args.bitrate_k,
                    quality,
                    args.start_time,
                    args.end_time,
                    speed=args.speed,
                    drum=args.drum,
                )
                markup = await _finish_voice(output, result, url, args)
                c, caption = caption, None
                await rs.reply(c, reply_markup=markup)

            create_task(worker())

    except Exception as e:
        log.exception('handle_yt_chosen_result: failed for %s', url)
        await rs.reply(truncate(f'❌ {type(e).__name__}: {e}', 200))
        return

    # Upload to staging chat to get file_id, then edit inline message.
    stage_caption = f'{url}\n{get_context().sender} {result_id} {args}'.strip()
    raw_payload = output.payload(audio_only)

    if (payload := await raw_payload.stage(stage_caption)) is not None:
        if isinstance(payload.content, MEDIA_TYPES):
            _media_cache[url] = payload
        else:
            log.error(f'Bad staged media: {payload}')
        log.info('Media ready: %s', payload)
        c, caption = caption, None
        await rs.reply(c, media=payload)
    else:
        await rs.reply('Failed: ' + url)
