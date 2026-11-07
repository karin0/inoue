import asyncio
import io
import json
import math
import tempfile

from pathlib import Path

from PIL import Image

from inoue.ffmpeg import capture_ffmpeg
from inoue.sticker import tgs_to_gif

FRAMES_LIMIT = 50 << 20
MAX_FRAMES = 16
GRID_SIDE = 1024
GAP = 4
# The frame rate at which an animated sticker is rendered, which bounds how
# close a frame lies to its time.
TGS_FPS = 10
TGS = 'application/x-tgsticker'
FRAMES_TIMEOUT = 60


def animated(mime: str) -> bool:
    return mime.startswith('video/') or mime in ('image/gif', TGS)


async def _probe(path: str) -> tuple[str, float, float]:
    '''The codec of the video stream of `path`, the time at which its last frame
    starts, and its duration.'''
    out = await capture_ffmpeg(
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=codec_name:packet=pts_time,duration_time',
        '-of',
        'json',
        path,
        prog='ffprobe',
        desc='frames',
    )
    probe = json.loads(out)
    # The container's duration is missing from a GIF and wrong in many video
    # stickers, while the timestamps of the packets hold in every format.
    packets = [
        (float(p['pts_time']), float(p.get('duration_time', 0)))
        for p in probe['packets']
        if 'pts_time' in p
    ]
    start = min(pts for pts, _ in packets)
    last, length = max(packets)
    return probe['streams'][0]['codec_name'], last - start, last + length - start


async def _frame(path: str, decoder: tuple[str, ...], at: float, cell: int) -> bytes:
    return await capture_ffmpeg(
        *decoder,
        '-ss',
        # A seek past the start of the last frame yields no frame.
        f'{math.floor(at * 1000) / 1000:.3f}',
        '-i',
        path,
        '-frames:v',
        '1',
        '-vf',
        f'scale={cell}:{cell}:force_original_aspect_ratio=decrease',
        '-f',
        'image2pipe',
        '-c:v',
        'png',
        'pipe:1',
        desc='frames',
    )


def _grid(frames: list[bytes], columns: int) -> bytes:
    images = [Image.open(io.BytesIO(f)).convert('RGBA') for f in frames]
    width, height = images[0].size
    rows = -(-len(images) // columns)
    grid = Image.new(
        'RGB', ((width + GAP) * columns - GAP, (height + GAP) * rows - GAP), 'lightgray'
    )
    for i, im in enumerate(images):
        cell = Image.new('RGBA', im.size, 'white')
        cell.alpha_composite(im)
        grid.paste(cell, ((width + GAP) * (i % columns), (height + GAP) * (i // columns)))
    out = io.BytesIO()
    grid.save(out, 'JPEG', quality=85)
    return out.getvalue()


async def grid(data: bytes, mime: str, count: int) -> tuple[bytes, list[float], float]:
    '''A JPEG grid of `count` frames of the animation `data` of `mime`, evenly
    spaced over its duration, row by row, with the time of each frame and the
    duration.'''
    try:
        async with asyncio.timeout(FRAMES_TIMEOUT):
            return await _grid_of(data, mime, count)
    except TimeoutError:
        raise RuntimeError(f'Extracting the frames took over {FRAMES_TIMEOUT} s.') from None


async def _grid_of(data: bytes, mime: str, count: int) -> tuple[bytes, list[float], float]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, 'media')
        path.write_bytes(data)
        if mime == TGS:
            gif = await tgs_to_gif(str(path), TGS_FPS)
            path.write_bytes(gif)
        codec, last, duration = await _probe(str(path))
        # Only libvpx-vp9 decodes the alpha of a video sticker, which ffmpeg's
        # own decoder composites onto black.
        decoder = ('-c:v', 'libvpx-vp9') if codec == 'vp9' else ()
        columns = math.ceil(math.sqrt(count))
        cell = (GRID_SIDE + GAP) // columns - GAP
        times = [last * (i + 0.5) / count for i in range(count)]
        frames = await asyncio.gather(*(_frame(str(path), decoder, t, cell) for t in times))
    return await asyncio.to_thread(_grid, frames, columns), times, duration
