import base64
import io
import json

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from PIL import Image
from telegram import PhotoSize, Sticker, StickerSet
from telegram.error import BadRequest

from inoue.ai import packs
from inoue.db import db

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from claude_agent_sdk import SdkMcpTool

    from inoue.ai.packs import StickersArgs


def webp(color: str) -> bytes:
    out = io.BytesIO()
    Image.new('RGBA', (128, 128), color).save(out, 'WEBP')
    return out.getvalue()


def sticker(
    i: int, *, animated: bool = False, thumbnail: bool = True, emoji: str | None = None
) -> Sticker:
    thumb = PhotoSize(f't{i}', f'tu{i}', 128, 128) if thumbnail else None
    return Sticker(
        f'f{i}', f'u{i}', 512, 512, animated, False, Sticker.REGULAR, thumbnail=thumb, emoji=emoji
    )


PACKS = {
    'cats_by_bot': StickerSet(
        'cats_by_bot',
        'Ca\u200bts',
        (
            sticker(0, emoji='🥰'),
            sticker(1, thumbnail=False),
            sticker(2, animated=True, thumbnail=False, emoji='😭'),
        ),
        Sticker.REGULAR,
    ),
    'dogs_by_bot': StickerSet('dogs_by_bot', 'Dogs', (sticker(3),), Sticker.REGULAR),
}
FILES = {'t0': webp('red'), 'f1': webp('blue')}


@pytest.fixture(autouse=True)
def telegram(monkeypatch: pytest.MonkeyPatch) -> Generator[AsyncMock]:
    async def get_sticker_set(name: str) -> StickerSet:
        # Telegram finds a pack by its name in any case.
        if (s := PACKS.get(name.lower())) is None:
            raise BadRequest('Stickerset_invalid')
        return s

    monkeypatch.setattr(packs.bot, 'get_sticker_set', get_sticker_set)
    monkeypatch.setattr(packs, 'download', download := AsyncMock(side_effect=FILES.get))
    yield download
    with db.conn:
        db.conn.execute('DELETE FROM AiStickerPack;')


def text(result: dict[str, Any]) -> str:
    return result['content'][0]['text']


async def run(tool: SdkMcpTool[StickersArgs], args: StickersArgs) -> dict[str, Any]:
    return await tool.handler(args)


def rgb(color: object) -> tuple[int, int, int]:
    # Pillow types a color of any mode, and an RGB image has three bands.
    return cast('tuple[int, int, int]', color)


def pixel(im: Image.Image, xy: tuple[int, int]) -> tuple[int, int, int]:
    return rgb(im.getpixel(xy))


async def test_the_tool_saves_and_removes_packs_by_their_names(tmp_path: Path):
    tool = packs.stickers_tool(str(tmp_path))
    assert json.loads(text(await run(tool, {}))) == []
    assert text(await run(tool, {'name': 'Cats_by_bot', 'save': True})) == 'Saved Cats.'
    assert (await run(tool, {'name': 'cats_by_bot', 'save': True}))['is_error']
    assert text(await run(tool, {'name': 'dogs_by_bot', 'save': True})) == 'Saved Dogs.'
    with pytest.raises(BadRequest):
        await run(tool, {'name': 'birds_by_bot', 'save': True})
    assert json.loads(text(await run(tool, {}))) == [
        {'name': 'cats_by_bot', 'title': 'Cats'},
        {'name': 'dogs_by_bot', 'title': 'Dogs'},
    ]
    assert text(await run(tool, {'name': 'CATS_by_bot', 'save': False})) == 'Removed CATS_by_bot.'
    assert (await run(tool, {'name': 'cats_by_bot', 'save': False}))['is_error']
    assert json.loads(text(await run(tool, {}))) == [{'name': 'dogs_by_bot', 'title': 'Dogs'}]


async def test_the_list_shows_the_error_of_a_pack_that_telegram_no_longer_has(tmp_path: Path):
    db.add_ai_sticker_pack('gone_by_bot')
    tool = packs.stickers_tool(str(tmp_path))
    assert json.loads(text(await run(tool, {}))) == [
        {'name': 'gone_by_bot', 'error': 'Stickerset_invalid'}
    ]


async def test_a_pack_shows_as_a_grid_that_is_drawn_once(tmp_path: Path, telegram: AsyncMock):
    tool = packs.stickers_tool(str(tmp_path))
    result = await run(tool, {'name': 'cats_by_bot'})
    assert text(result) == (
        'Cats, whose stickers the send tool sends as `cats_by_bot/<number>`. '
        'The emoji of each: 0 🥰, 2 😭'
    )
    shown = result['content'][1]
    assert shown['mimeType'] == 'image/jpeg'
    grid = Image.open(io.BytesIO(base64.b64decode(shown['data'])))
    width = packs.CELL + packs.GAP
    assert grid.size == (3 * width, packs.LABEL + packs.CELL + packs.GAP)
    # The thumbnail of a sticker, the file of a static one without a thumbnail,
    # and nothing for an animated one without a thumbnail, each below the strip
    # of its number.
    middle = packs.CELL // 2
    y = packs.LABEL + middle
    r, g, b = pixel(grid, (middle, y))
    assert r > 200 > g
    r, g, b = pixel(grid, (width + middle, y))
    assert b > 200 > r
    assert pixel(grid, (2 * width + middle, y)) == (255, 255, 255)
    # A number stays in its strip, and the gap between two cells is gray.
    strip = grid.crop((0, 0, packs.CELL, packs.LABEL))
    colors = [rgb(c) for _, c in strip.getcolors(packs.CELL * packs.LABEL) or ()]
    assert any(max(c) < 100 for c in colors)
    assert not any(c[0] > 200 > c[1] for c in colors)
    r, g, b = pixel(grid, (packs.CELL + packs.GAP // 2, y))
    assert 150 < r < 240
    assert [c.args for c in telegram.await_args_list] == [('t0',), ('f1',)]

    assert await run(tool, {'name': 'cats_by_bot'}) == result
    assert telegram.await_count == 2
    assert len(list((tmp_path / packs.GRID_DIR).iterdir())) == 1


async def test_a_pack_without_emoji_shows_no_list(tmp_path: Path):
    result = await run(packs.stickers_tool(str(tmp_path)), {'name': 'dogs_by_bot'})
    assert text(result) == 'Dogs, whose stickers the send tool sends as `dogs_by_bot/<number>`.'
