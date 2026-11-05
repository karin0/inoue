'''The sticker packs that Claude shows, saves and sends stickers from.'''

import asyncio
import hashlib
import io
import json

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool
from PIL import Image, ImageDraw, ImageFont
from telegram.error import TelegramError

from bot import StickerPayload, bot, download
from inoue.db import db
from inoue.text import visible

from .chat_tools import ToolResult, error, image

if TYPE_CHECKING:
    from claude_agent_sdk import SdkMcpTool
    from telegram import Sticker, StickerSet

GRID_DIR = 'stickers'
CELL = 96
# The strip above each sticker that holds its number.
LABEL = 16
GAP = 4
COLUMNS = 10


class StickersArgs(TypedDict):
    name: NotRequired[str]
    save: NotRequired[bool]


async def sticker(address: str) -> StickerPayload[Sticker]:
    '''The sticker at `address`, written as `<pack>/<number>`.'''
    name, _, number = address.rpartition('/')
    stickers = (await bot.get_sticker_set(name)).stickers
    if not (number.isdigit() and int(number) < len(stickers)):
        raise ValueError(f'No sticker {address}.')
    return StickerPayload(stickers[int(number)])


async def _thumbnail(s: Sticker) -> bytes | None:
    # Telegram keeps a thumbnail of nearly every sticker, and the file of a
    # static one is an image as well.
    if (f := s.thumbnail or (None if s.is_animated or s.is_video else s)) is None:
        return None
    return await download(f.file_id)


def _grid(thumbnails: list[bytes | None]) -> bytes:
    width, height = CELL + GAP, LABEL + CELL + GAP
    rows = -(-len(thumbnails) // COLUMNS)
    grid = Image.new('RGB', (width * min(len(thumbnails), COLUMNS), height * rows), 'lightgray')
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(LABEL - 2)
    for i, data in enumerate(thumbnails):
        x, y = width * (i % COLUMNS), height * (i // COLUMNS)
        draw.rectangle((x, y, x + CELL - 1, y + LABEL + CELL - 1), 'white')
        draw.text((x + 2, y), str(i), 'black', font)
        if data is not None:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert('RGBA')
                im.thumbnail((CELL, CELL))
                at = (x + (CELL - im.width) // 2, y + LABEL + (CELL - im.height) // 2)
                grid.paste(im, at, im)
    out = io.BytesIO()
    grid.save(out, 'JPEG', quality=85)
    return out.getvalue()


async def _show(cwd: str, s: StickerSet) -> ToolResult:
    # A pack's stickers can change, and the file name changes with them.
    digest = hashlib.sha256(' '.join(x.file_unique_id for x in s.stickers).encode()).hexdigest()
    path = Path(cwd, GRID_DIR, f'{s.name}-{digest[:16]}.jpg')
    if path.exists():
        data = path.read_bytes()
    else:
        thumbnails = await asyncio.gather(*map(_thumbnail, s.stickers))
        data = await asyncio.to_thread(_grid, thumbnails)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    text = f'{visible(s.title)}, whose stickers the send tool sends as `{s.name}/<number>`.'
    if emoji := ', '.join(f'{i} {x.emoji}' for i, x in enumerate(s.stickers) if x.emoji):
        text += f' The emoji of each: {emoji}'
    return {'content': [{'type': 'text', 'text': text}, *image(data, 'image/jpeg')['content']]}


async def _saved() -> ToolResult:
    async def entry(name: str) -> dict[str, str]:
        try:
            return {'name': name, 'title': visible((await bot.get_sticker_set(name)).title)}
        except TelegramError as e:
            return {'name': name, 'error': str(e)}

    entries = await asyncio.gather(*map(entry, db.ai_sticker_packs()))
    return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}


def stickers_tool(cwd: str) -> SdkMcpTool[StickersArgs]:
    @tool(
        'stickers',
        'Without `name`, list the sticker packs that you saved. With the `name` of a pack, '
        'such as the `pack` of a sticker, show the pack as a grid of its stickers, each '
        'with its number. With `save`, save the pack when it is true, or remove it from '
        'the saved packs when it is false, without showing it.',
        StickersArgs,
    )
    async def stickers(args: StickersArgs) -> ToolResult:
        if (name := args.get('name')) is None:
            return await _saved()
        match args.get('save'):
            case None:
                return await _show(cwd, await bot.get_sticker_set(name))
            case True:
                s = await bot.get_sticker_set(name)
                if not db.add_ai_sticker_pack(s.name):
                    return error(f'{s.name} is already saved.')
                return {'content': [{'type': 'text', 'text': f'Saved {visible(s.title)}.'}]}
            case False:
                if not db.delete_ai_sticker_pack(name):
                    return error(f'{name} is not saved.')
                return {'content': [{'type': 'text', 'text': f'Removed {name}.'}]}

    return stickers
