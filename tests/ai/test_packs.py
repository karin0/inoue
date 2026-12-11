import base64
import io
import json

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from PIL import Image
from telegram import PhotoSize, Sticker, StickerSet
from telegram.error import BadRequest

from bot import MediaPayload, PhotoPayload, StickerPayload
from inoue.ai import chat_tools, packs
from inoue.ai.known import Known
from inoue.db import db

from .conftest import agent_at

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from claude_agent_sdk import SdkMcpTool

    from inoue.ai.chat_tools import AgentKey
    from inoue.ai.chat_tools import History as ChatHistory
    from inoue.ai.packs import StickersArgs


def webp(color: str) -> bytes:
    out = io.BytesIO()
    Image.new('RGBA', (128, 128), color).save(out, 'WEBP')
    return out.getvalue()


def sticker(
    i: int,
    *,
    animated: bool = False,
    thumbnail: bool = True,
    emoji: str | None = None,
    pack: str = 'cats_by_bot',
) -> Sticker:
    thumb = PhotoSize(f't{i}', f'tu{i}', 128, 128) if thumbnail else None
    return Sticker(
        f'f{i}',
        f'u{i}',
        512,
        512,
        animated,
        False,
        Sticker.REGULAR,
        thumbnail=thumb,
        emoji=emoji,
        set_name=pack,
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
    'dogs_by_bot': StickerSet(
        'dogs_by_bot', 'Dogs', (sticker(3, pack='dogs_by_bot'),), Sticker.REGULAR
    ),
}
FILES = {'t0': webp('red'), 'f1': webp('blue')}
# The time of every note, 2026-11-09 13:46 in the zone of the tests.
NOW = 1794199560
AT = '2026-11-09 Mon 13:46'


@pytest.fixture(autouse=True)
def telegram(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[AsyncMock]:
    async def get_sticker_set(name: str) -> StickerSet:
        # Telegram finds a pack by its name in any case.
        if (s := PACKS.get(name.lower())) is None:
            raise BadRequest('Stickerset_invalid')
        return s

    monkeypatch.setattr(packs.bot, 'get_sticker_set', get_sticker_set)
    monkeypatch.setattr(packs.time, 'time', lambda: NOW)
    monkeypatch.setattr(packs, 'GRID_DIR', tmp_path / 'grids')
    monkeypatch.setattr(packs, 'download', download := AsyncMock(side_effect=FILES.get))
    yield download
    with db.conn:
        db.conn.execute('DELETE FROM AiStickerPack;')
        db.conn.execute('DELETE FROM AiStickerNote;')
        db.conn.execute('DELETE FROM AiSession;')


def text(result: dict[str, Any]) -> str:
    return result['content'][0]['text']


NOTHING = Known({}, {}, {}, None)


def stickers_tool(
    history: ChatHistory | None, agent: AgentKey | None, known: Known = NOTHING
) -> SdkMcpTool[StickersArgs]:
    async def read() -> Known:
        return known

    return packs.stickers_tool(history, agent, read)


async def run(tool: SdkMcpTool[StickersArgs], args: StickersArgs) -> dict[str, Any]:
    return await tool.handler(args)


def rgb(color: object) -> tuple[int, int, int]:
    # Pillow types a color of any mode, and an RGB image has three bands.
    return cast('tuple[int, int, int]', color)


def pixel(im: Image.Image, xy: tuple[int, int]) -> tuple[int, int, int]:
    return rgb(im.getpixel(xy))


async def test_the_tool_saves_and_removes_packs_by_their_names():
    tool = stickers_tool(None, None)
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


async def test_the_list_shows_the_error_of_a_pack_that_telegram_no_longer_has():
    db.add_ai_sticker_pack('gone_by_bot')
    tool = stickers_tool(None, None)
    assert json.loads(text(await run(tool, {}))) == [
        {'name': 'gone_by_bot', 'error': 'Stickerset_invalid'}
    ]


async def test_a_pack_shows_as_a_grid_that_is_drawn_once(telegram: AsyncMock):
    tool = stickers_tool(None, None)
    result = await run(tool, {'name': 'cats_by_bot'})
    assert json.loads(text(result))['pack'] == 'cats_by_bot'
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
    assert len(list(packs.GRID_DIR.iterdir())) == 1


@pytest.mark.parametrize('count', [111, 120, 200])
async def test_the_grid_of_a_large_pack_shrinks_its_cells_to_fill_the_side_that_the_api_takes(
    monkeypatch: pytest.MonkeyPatch, count: int
):
    stickers = tuple(sticker(i, animated=True, thumbnail=False) for i in range(count))
    monkeypatch.setitem(
        PACKS, 'big_by_bot', StickerSet('big_by_bot', 'Big', stickers, Sticker.REGULAR)
    )
    result = await run(stickers_tool(None, None), {'name': 'big_by_bot'})
    grid = Image.open(io.BytesIO(base64.b64decode(result['content'][1]['data'])))
    rows = -(-count // packs.COLUMNS)
    cell = grid.width // packs.COLUMNS - packs.GAP
    assert cell < packs.CELL
    assert grid.height == rows * (packs.LABEL + cell + packs.GAP)
    assert 0 <= chat_tools.IMAGE_SIDE - grid.height < rows


class History:
    '''A chat whose message 1 has a sticker of `cats_by_bot` and message 2 a
    photo.'''

    async def payload(self, message_id: int) -> MediaPayload:
        match message_id:
            case 1:
                return StickerPayload(sticker(2, emoji='😭'))
            case 2:
                return PhotoPayload('p')
            case _:
                raise ValueError(f'No message {message_id} in this chat.')


def placed(reader: AgentKey | None) -> dict[str, Any]:
    '''The third sticker of the cats as a message shows it to `reader`.'''
    return packs.place('cats_by_bot', 2, packs.notes(('u2',), reader).get('u2', {}))


async def test_a_note_finds_its_sticker_at_its_number_in_its_pack():
    tool = stickers_tool(cast('ChatHistory', History()), None)
    # The result gives where and when the note appears, which the call lacks.
    result = await run(tool, {'note': 'Hugs', 'sticker': 'Cats_By_Bot/00'})
    assert json.loads(text(result)) == {'sticker': 'cats_by_bot/0', 'noted_at': AT}
    result = await run(tool, {'note': 'crying hug', 'message_id': 1})
    assert json.loads(text(result)) == {'sticker': 'cats_by_bot/2', 'noted_at': AT}
    await run(tool, {'note': 'a dog', 'sticker': 'dogs_by_bot/0'})
    assert json.loads(text(await run(tool, {'query': 'HUG'}))) == [
        {'sticker': 'cats_by_bot/0', 'emoji': '🥰', 'noted_at': AT, 'note': 'Hugs'},
        {'sticker': 'cats_by_bot/2', 'emoji': '😭', 'noted_at': AT, 'note': 'crying hug'},
    ]
    # A note replaces the earlier note of its author on its sticker.
    await run(tool, {'note': 'sobbing', 'message_id': 1})
    assert json.loads(text(await run(tool, {'query': 'hug'}))) == [
        {'sticker': 'cats_by_bot/0', 'emoji': '🥰', 'noted_at': AT, 'note': 'Hugs'}
    ]


async def test_each_session_writes_and_reads_only_the_notes_of_its_agent(telegram: AsyncMock):
    main, claw, guest = (stickers_tool(None, a) for a in (agent_at(3), agent_at(5), None))
    # A note written before notes had times has none.
    with db.conn:
        db.conn.execute(
            'INSERT INTO AiStickerNote (file_unique_id, pack, agent, note) '
            "VALUES ('u0', 'cats_by_bot', ?, 'old');",
            (agent_at(3),),
        )
    await run(main, {'note': 'crying', 'sticker': 'cats_by_bot/2'})
    await run(claw, {'note': 'sobbing', 'sticker': 'cats_by_bot/2'})
    await run(main, {'note': 'weeping', 'sticker': 'cats_by_bot/2'})
    await run(guest, {'note': 'tears', 'sticker': 'cats_by_bot/2'})
    await run(claw, {'note': 'a dog', 'sticker': 'dogs_by_bot/0'})
    result = await run(main, {'name': 'cats_by_bot', 'text_only': True})
    assert len(result['content']) == 1
    assert json.loads(text(result)) == {
        'pack': 'cats_by_bot',
        'title': 'Cats',
        'stickers': [
            {'number': 0, 'emoji': '🥰', 'note': 'old'},
            {'number': 1, 'emoji': None},
            {'number': 2, 'emoji': '😭', 'noted_at': AT, 'note': 'weeping'},
        ],
    }
    telegram.assert_not_called()
    assert not packs.GRID_DIR.exists()
    assert placed(agent_at(5)) == {'sticker': 'cats_by_bot/2', 'noted_at': AT, 'note': 'sobbing'}
    # The time follows the note, which it belongs to rather than to the sticker.
    assert list(placed(agent_at(5))) == ['sticker', 'note', 'noted_at']
    assert placed(None) == {'sticker': 'cats_by_bot/2', 'noted_at': AT, 'note': 'tears'}
    assert json.loads(text(await run(claw, {'query': 'i'}))) == [
        {'sticker': 'cats_by_bot/2', 'emoji': '😭', 'noted_at': AT, 'note': 'sobbing'}
    ]
    assert json.loads(text(await run(guest, {'query': 'o'}))) == []

    assert text(await run(claw, {'note': '', 'sticker': 'cats_by_bot/2'})) == 'Deleted your note.'
    assert (await run(claw, {'note': '', 'sticker': 'cats_by_bot/2'}))['is_error']
    assert placed(agent_at(5)) == {'sticker': 'cats_by_bot/2'}
    assert placed(agent_at(3))['note'] == 'weeping'


async def test_a_sticker_alone_reads_its_note():
    tool = stickers_tool(None, None)
    assert json.loads(text(await run(tool, {'sticker': 'cats_by_bot/2'}))) == {
        'sticker': 'cats_by_bot/2',
        'emoji': '😭',
    }
    await run(tool, {'note': 'crying', 'sticker': 'cats_by_bot/2'})
    assert json.loads(text(await run(tool, {'sticker': 'cats_by_bot/2'}))) == {
        'sticker': 'cats_by_bot/2',
        'emoji': '😭',
        'noted_at': AT,
        'note': 'crying',
    }


async def test_a_pack_gives_the_notes_that_the_context_holds_as_true():
    known = Known({}, {}, {}, None, notes={'cats_by_bot/0': {'noted_at': AT, 'note': 'hug'}})
    tool = stickers_tool(None, None, known)
    await run(tool, {'note': 'hug', 'sticker': 'cats_by_bot/0'})
    await run(tool, {'note': 'crying', 'sticker': 'cats_by_bot/2'})
    listing = json.loads(text(await run(tool, {'name': 'cats_by_bot', 'text_only': True})))
    assert listing['stickers'] == [
        {'number': 0, 'emoji': '🥰', 'note': True},
        {'number': 1, 'emoji': None},
        {'number': 2, 'emoji': '😭', 'noted_at': AT, 'note': 'crying'},
    ]


async def test_a_note_of_a_sticker_that_left_its_pack_says_so(monkeypatch: pytest.MonkeyPatch):
    tool = stickers_tool(None, None)
    await run(tool, {'note': 'hug', 'sticker': 'cats_by_bot/0'})
    await run(tool, {'note': 'dog hug', 'sticker': 'dogs_by_bot/0'})
    cats = PACKS['cats_by_bot']
    monkeypatch.setitem(
        PACKS,
        'cats_by_bot',
        StickerSet(cats.name, cats.title, cats.stickers[1:], cats.sticker_type),
    )
    monkeypatch.delitem(PACKS, 'dogs_by_bot')
    assert json.loads(text(await run(tool, {'query': 'hug'}))) == [
        {
            'pack': 'cats_by_bot',
            'noted_at': AT,
            'note': 'hug',
            'error': 'gone from its pack',
        },
        {
            'pack': 'dogs_by_bot',
            'noted_at': AT,
            'note': 'dog hug',
            'error': 'Stickerset_invalid',
        },
    ]


@pytest.mark.parametrize(
    ('args', 'message'),
    [
        ({'note': 'x', 'message_id': 2}, 'Message 2 has no sticker'),
        ({'note': 'x', 'message_id': 3}, 'No message 3'),
    ],
)
async def test_a_note_needs_a_sticker(args: StickersArgs, message: str):
    tool = stickers_tool(cast('ChatHistory', History()), None)
    with pytest.raises(ValueError, match=message):
        await run(tool, args)
    assert db.ai_sticker_notes('', None) == []


async def test_a_note_whose_pack_telegram_fails_to_give_is_not_written(
    monkeypatch: pytest.MonkeyPatch,
):
    tool = stickers_tool(cast('ChatHistory', History()), None)
    monkeypatch.setattr(packs.bot, 'get_sticker_set', AsyncMock(side_effect=BadRequest('down')))
    with pytest.raises(BadRequest):
        await run(tool, {'note': 'x', 'message_id': 1})
    assert db.ai_sticker_notes('', None) == []


async def test_a_note_by_a_message_needs_the_history_of_the_chat():
    with pytest.raises(ValueError, match='no history'):
        await run(stickers_tool(None, None), {'note': 'x', 'message_id': 1})


@pytest.mark.parametrize(
    'args',
    [
        {'name': 'cats_by_bot', 'query': 'x'},
        {'note': 'x'},
        {'note': 'x', 'sticker': 'cats_by_bot/0', 'message_id': 1},
        {'save': True},
    ],
)
async def test_the_tool_takes_one_use_at_a_time(args: StickersArgs):
    result = await run(stickers_tool(None, None), args)
    assert result['is_error']
    assert text(result).startswith('Give')
