import asyncio
import gzip
import os
import tempfile

from collections.abc import Awaitable, Collection
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import cast

from pathvalidate import sanitize_filename
from PIL import Image, ImageOps
from rlottie_python.rlottie_wrapper import LottieAnimation
from telegram import Animation, Document, Message, PhotoSize, Sticker
from telegram.constants import ChatAction

from bot import DocumentPayload, MessageArg, Responder, bot, command

from .ffmpeg import capture_ffmpeg, communicate
from .log import log

STICKER_SIDE = 512
MAX_FILE_SIZE = 10 << 20
MAX_WEBM_SIZE = 256_000

GIFSKI = 'gifski'
GIF_QUALITY = 90
ASSETS_DIR = 'assets/sticker'

WEBM_ARGS = (
    '-vf',
    f'scale=w={STICKER_SIDE}:h={STICKER_SIDE}:force_original_aspect_ratio=decrease',
    '-c:v',
    'libvpx-vp9',
    '-f',
    'webm',
    '-an',
    'pipe:1',
)


REMBG = 'rembg'
# Scales a static sticker up to a side of 512 px, which a sticker set needs, and
# which blurs a small image.
FILL = '512'
STICKER_WORDS = frozenset((REMBG, FILL))


def to_webp(src: str, rembg: bool, fill: bool) -> bytes:
    img = Image.open(src)
    log.info('to_webp: %s, %d x %d', img.format, *img.size)
    if img.mode not in ('RGBA', 'RGB', 'P'):
        img = img.convert('RGBA')

    if rembg:
        log.info('to_webp: invoking rembg!')
        from rembg import remove

        img = cast(Image.Image, remove(img))
        img = img.crop(img.getchannel('A').getbbox())

    box = (STICKER_SIDE, STICKER_SIDE)
    if fill:
        img = ImageOps.contain(img, box, Image.Resampling.LANCZOS)
    else:
        img.thumbnail(box, Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, 'webp', lossless=True)
    return buf.getvalue()


async def to_webm(src: str) -> bytes:
    base = ('-t', '3', '-i', src)
    data = await capture_ffmpeg(*base, '-lossless', '1', *WEBM_ARGS, desc='webm/lossless')
    if len(data) <= MAX_WEBM_SIZE:
        return data
    log.info('Lossless webm too large (%d B), retrying lossy', len(data))
    return await capture_ffmpeg(*base, *WEBM_ARGS, desc='webm/lossy')


# Transparent animated GIF: reserve a palette slot for transparency and map
# low-alpha source pixels onto it. `-transdiff` disables GIF frame-diff
# transparency, which otherwise ghosts the real alpha into a blotchy
# background. bayer dithering keeps flat sticker art free of the noise that
# error-diffusion (the default) sprays across solid regions.
GIF_FILTER = (
    'split[a][b];'
    '[a]palettegen=reserve_transparent=1:stats_mode=full[p];'
    '[b][p]paletteuse=alpha_threshold=128:dither=bayer:bayer_scale=3'
)


async def webm_to_gif(src: str) -> bytes:
    return await capture_ffmpeg(
        # Telegram video stickers carry alpha as a VP9 side-channel that ffmpeg's
        # native decoder silently drops (compositing onto black). Only libvpx-vp9
        # decodes it, so the filter graph below actually sees the transparency.
        '-c:v',
        'libvpx-vp9',
        '-i',
        src,
        '-filter_complex',
        GIF_FILTER,
        '-gifflags',
        '-transdiff',
        '-f',
        'gif',
        'pipe:1',
        desc='webm/gif',
    )


async def _run(*args: str) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await communicate(proc)
    if proc.returncode:
        raise RuntimeError(f'{args[0]} failed: {err.decode(errors="replace").strip()}')
    return out


def open_tgs(data: bytes) -> LottieAnimation:
    '''The animation of the animated sticker file `data`.'''
    lottie = LottieAnimation.from_data(gzip.decompress(data).decode())
    # rlottie leaves the animation null on data that it cannot read.
    if not lottie.animation_p:
        raise ValueError('The file is not a Lottie animation.')
    return lottie


def tgs_frames(lottie: LottieAnimation) -> int:
    # rlottie counts the out point as a frame, while the animation ends before it.
    return lottie.lottie_animation_get_totalframe() - 1


def _render_tgs(data: bytes, dir: str) -> tuple[list[str], float]:
    '''Write each frame of the animated sticker file `data` to `dir`, and return
    their paths in order and the frame rate.'''
    paths = []
    with open_tgs(data) as lottie:
        for i in range(tgs_frames(lottie)):
            frame = lottie.render_pillow_frame(i, width=STICKER_SIDE, height=STICKER_SIDE)
            paths.append(path := str(Path(dir, f'{i}.png')))
            frame.save(path, compress_level=1)
        return paths, lottie.lottie_animation_get_framerate()


async def tgs_to_gif(path: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        frames, fps = await asyncio.to_thread(_render_tgs, Path(path).read_bytes(), tmp)
        return await _run(
            GIFSKI,
            *('--quiet', '--output', '-', '--fps', f'{fps:g}', '--quality', str(GIF_QUALITY)),
            *frames,
        )


class TooLarge(ValueError):
    pass


async def download(media: Sticker | PhotoSize | Animation | Document, ext: str) -> str:
    if (media.file_size or 0) > MAX_FILE_SIZE:
        raise TooLarge

    f = await bot.get_file(media.file_id)
    if f.file_path and os.path.isfile(f.file_path):
        log.info('sticker: Local: %s', os.path.basename(f.file_path))
        return f.file_path

    if file_name := getattr(media, 'file_name', f.file_path):
        ext = os.path.splitext(file_name)[1].lower() or ext

    dst = os.path.join(ASSETS_DIR, sanitize_filename(media.file_unique_id + ext))
    if os.path.isfile(dst):
        log.info('sticker: Cached: %s', dst)
        return dst

    os.makedirs(ASSETS_DIR, exist_ok=True)
    await f.download_to_drive(dst)
    log.info('sticker: Downloaded: %s', dst)
    return dst


async def send(
    rs: Responder,
    data: bytes | str | Awaitable[bytes],
    base: str | None,
    ext: str,
    caption: str | None = None,
    raw: bool = False,
):
    name = (base and os.path.splitext(base)[0] or 'out') + ext
    content: bytes | Path
    if isinstance(data, str):
        content = Path(data)
        log.info('sticker: send: %s (%s)', name, content.name)
    elif isinstance(data, bytes):
        content = data
        log.info('sticker: send: %s (%d B)', name, len(data))
    else:
        content = await cast(Awaitable[bytes], data)
        log.info('sticker: send: %s (%d B)', name, len(content))

    return await rs.reply(
        caption, media=DocumentPayload(content, filename=name, disable_content_type_detection=raw)
    )


type StickerMedia = Sticker | PhotoSize | Animation | Document


def sticker_media(msg: Message) -> StickerMedia | None:
    '''The media of `msg` that a sticker converts from or to.'''
    if sti := msg.sticker:
        return sti
    if photos := msg.photo:
        return next(
            (p for p in photos if p.width >= STICKER_SIDE or p.height >= STICKER_SIDE), photos[-1]
        )
    if ani := msg.animation:
        return ani
    if (doc := msg.document) is not None and (
        _is_motion(doc) or (doc.mime_type or '').startswith('image')
    ):
        return doc


def _is_motion(doc: Document) -> bool:
    return _ext(doc) == '.gif' or (doc.mime_type or '').startswith('video')


def _ext(doc: Document) -> str:
    return os.path.splitext(doc.file_name or '')[1].lower()


@dataclass(frozen=True, slots=True)
class StickerRequest:
    media: StickerMedia
    rembg: bool
    fill: bool

    @staticmethod
    def of(media: StickerMedia, words: Collection[str]) -> StickerRequest:
        return StickerRequest(media, REMBG in words, FILL in words)


async def make_sticker(rs: Responder, req: StickerRequest):
    try:
        await _make_sticker(rs, req)
    except TooLarge:
        await rs.reply_cached('File is too large.')


async def _make_sticker(rs: Responder, req: StickerRequest):
    match media := req.media:
        case Sticker(set_name=base, emoji=emoji):
            if media.is_video:
                with rs.keep_chat_action(ChatAction.UPLOAD_VIDEO):
                    path = await download(media, '.webm')
                    await asyncio.gather(
                        send(rs, path, base, '.webm', emoji, raw=True),
                        send(rs, webm_to_gif(path), base, '.gif', emoji, raw=True),
                    )
            elif media.is_animated:
                with rs.keep_chat_action(ChatAction.UPLOAD_VIDEO):
                    path = await download(media, '.tgs')
                    await send(rs, tgs_to_gif(path), base, '.gif', emoji, raw=True)
            else:
                with rs.keep_chat_action(ChatAction.UPLOAD_PHOTO):
                    path = await download(media, '.webp')
                    await send(rs, path, base, '.webp', emoji, raw=True)
        case PhotoSize():
            with rs.keep_chat_action(ChatAction.CHOOSE_STICKER):
                path = await download(media, '.jpg')
                await send(rs, asyncio.to_thread(to_webp, path, req.rembg, req.fill), None, '.webp')
        case Animation():
            with rs.keep_chat_action(ChatAction.UPLOAD_VIDEO):
                path = await download(media, '.mp4')
                await send(rs, to_webm(path), media.file_name, '.webm')
        case Document() if _is_motion(media):
            with rs.keep_chat_action(ChatAction.UPLOAD_VIDEO):
                path = await download(media, _ext(media))
                await send(rs, to_webm(path), media.file_name, '.webm')
        case Document():
            with rs.keep_chat_action(ChatAction.CHOOSE_STICKER):
                path = await download(media, _ext(media))
                await send(
                    rs,
                    asyncio.to_thread(to_webp, path, req.rembg, req.fill),
                    media.file_name,
                    '.webp',
                )


@command(public=True)
async def handle_sticker(rs: Responder, arg: MessageArg):
    '''Converts between images and stickers'''
    if (media := rs.extract(sticker_media)) is None:
        return await rs.reply_cached(
            'Send or reply to a photo/animation to convert it into a sticker.'
        )
    await make_sticker(rs, StickerRequest.of(media, arg.split()))
