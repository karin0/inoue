'''The sticker packs that Claude shows, saves and sends stickers from.'''

import asyncio
import hashlib
import io
import json
import time

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import tool
from PIL import Image, ImageDraw, ImageFont
from telegram import Sticker
from telegram.error import TelegramError

from bot import StickerPayload, bot, download
from inoue.db import db
from inoue.log import log
from inoue.text import visible

from .agents import agent_id
from .chat_tools import IMAGE_SIDE, ToolResult, error, image, stamp

if TYPE_CHECKING:
    from collections.abc import Iterable

    from claude_agent_sdk import SdkMcpTool
    from telegram import StickerSet

    from .chat_tools import Fields, History

GRID_DIR = 'stickers'
# The side of a cell, which shrinks so that the grid of a large pack fits
# `IMAGE_SIDE`. Telegram keeps thumbnails of 320 pixels.
CELL = 160
# The strip above each sticker that holds its number.
LABEL = 16
GAP = 4
COLUMNS = 10


class StickersArgs(TypedDict):
    name: NotRequired[str]
    save: NotRequired[bool]
    note: NotRequired[str]
    sticker: NotRequired[str]
    message_id: NotRequired[int]
    query: NotRequired[str]
    text_only: NotRequired[bool]


async def sticker(address: str) -> StickerPayload[Sticker]:
    '''The sticker at `address`, written as `<pack>/<number>`.'''
    name, _, number = address.rpartition('/')
    stickers = (await bot.get_sticker_set(name)).stickers
    if not (number.isdigit() and int(number) < len(stickers)):
        raise ValueError(f'No sticker {address}.')
    return StickerPayload(stickers[int(number)])


async def fetch(names: Iterable[str]) -> dict[str, StickerSet | None]:
    '''The packs named `names`, each None when Telegram fails to return it.'''

    async def pack(name: str) -> StickerSet | None:
        try:
            return await bot.get_sticker_set(name)
        except TelegramError as e:
            log.warning('packs: %s: %s', name, e)
            return None

    unique = list(dict.fromkeys(names))
    return dict(zip(unique, await asyncio.gather(*map(pack, unique)), strict=True))


def _note(agent: int | None, at: int | None, text: str) -> Fields:
    '''A note with the id of the agent that wrote it, which is None when the
    author is unknown.'''
    note: Fields = {'agent': None if agent is None else agent_id(agent)}
    if at is not None:
        note['at'] = stamp(datetime.fromtimestamp(at))
    note['note'] = text
    return note


def _notes(file_unique_ids: Iterable[str]) -> dict[str, list[Fields]]:
    return {
        unique_id: [_note(*n) for n in notes]
        for unique_id, notes in db.ai_sticker_notes_of(file_unique_ids).items()
    }


def place(name: str, number: int | None, unique_id: str | None) -> Fields:
    '''The address of the sticker numbered `number` in the pack `name`, or the
    pack alone without the number, with the notes of the sticker whose unique id
    is `unique_id`.'''
    fields: Fields = {'sticker': f'{name}/{number}'} if number is not None else {'pack': name}
    if unique_id is not None and (notes := _notes((unique_id,)).get(unique_id)):
        fields['notes'] = notes
    return fields


async def _thumbnail(s: Sticker) -> bytes | None:
    # Telegram keeps a thumbnail of nearly every sticker, and the file of a
    # static one is an image as well.
    if (f := s.thumbnail or (None if s.is_animated or s.is_video else s)) is None:
        return None
    return await download(f.file_id)


def _cell(count: int) -> int:
    return min(CELL, IMAGE_SIDE // -(-count // COLUMNS) - LABEL - GAP)


def _grid(thumbnails: list[bytes | None], cell: int) -> bytes:
    width, height = cell + GAP, LABEL + cell + GAP
    rows = -(-len(thumbnails) // COLUMNS)
    grid = Image.new('RGB', (width * min(len(thumbnails), COLUMNS), height * rows), 'lightgray')
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(LABEL - 2)
    for i, data in enumerate(thumbnails):
        x, y = width * (i % COLUMNS), height * (i // COLUMNS)
        draw.rectangle((x, y, x + cell - 1, y + LABEL + cell - 1), 'white')
        draw.text((x + 2, y), str(i), 'black', font)
        if data is not None:
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert('RGBA')
                im.thumbnail((cell, cell))
                at = (x + (cell - im.width) // 2, y + LABEL + (cell - im.height) // 2)
                grid.paste(im, at, im)
    out = io.BytesIO()
    grid.save(out, 'JPEG', quality=85)
    return out.getvalue()


async def _grid_of(cwd: str, s: StickerSet) -> bytes:
    # A pack's stickers can change, and the file name changes with them.
    digest = hashlib.sha256(' '.join(x.file_unique_id for x in s.stickers).encode()).hexdigest()
    cell = _cell(len(s.stickers))
    path = Path(cwd, GRID_DIR, f'{s.name}-{cell}-{digest[:16]}.jpg')
    if path.exists():
        data = path.read_bytes()
    else:
        thumbnails = await asyncio.gather(*map(_thumbnail, s.stickers))
        data = await asyncio.to_thread(_grid, thumbnails, cell)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return data


async def _show(cwd: str, s: StickerSet, *, grid: bool) -> ToolResult:
    notes = _notes(x.file_unique_id for x in s.stickers)
    entries: list[Fields] = []
    for i, x in enumerate(s.stickers):
        entry: Fields = {'number': i, 'emoji': x.emoji}
        if (n := notes.get(x.file_unique_id)) is not None:
            entry['notes'] = n
        entries.append(entry)
    listing = {'pack': s.name, 'title': visible(s.title), 'stickers': entries}
    content = [{'type': 'text', 'text': json.dumps(listing, ensure_ascii=False)}]
    if grid:
        content += image(await _grid_of(cwd, s), 'image/jpeg')['content']
    return {'content': content}


async def _saved() -> ToolResult:
    async def entry(name: str) -> dict[str, str]:
        try:
            return {'name': name, 'title': visible((await bot.get_sticker_set(name)).title)}
        except TelegramError as e:
            return {'name': name, 'error': str(e)}

    entries = await asyncio.gather(*map(entry, db.ai_sticker_packs()))
    return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}


async def _noted(query: str) -> ToolResult:
    notes = db.ai_sticker_notes(query)

    async def pack(name: str) -> StickerSet | TelegramError:
        try:
            return await bot.get_sticker_set(name)
        except TelegramError as e:
            return e

    names = list({name: None for _, name, *_ in notes})
    packs = dict(zip(names, await asyncio.gather(*map(pack, names)), strict=True))
    entries: list[Fields] = []
    for unique_id, name, agent, at, text in notes:
        note = _note(agent, at, text)
        match packs[name]:
            case TelegramError() as e:
                entries.append({'pack': name, **note, 'error': str(e)})
            case s:
                found = [(i, x) for i, x in enumerate(s.stickers) if x.file_unique_id == unique_id]
                if not found:
                    entries.append({'pack': name, **note, 'error': 'gone from its pack'})
                for i, x in found:
                    entries.append({'sticker': f'{s.name}/{i}', 'emoji': x.emoji, **note})
    return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}


def stickers_tool(cwd: str, history: History | None, agent: int | None) -> SdkMcpTool[StickersArgs]:
    '''The stickers tool, whose notes `agent` writes, which is the topic of an
    agent of the private chat of `USER_ID` or None for any other chat.'''

    async def of_message(message_id: int) -> Sticker:
        if history is None:
            raise ValueError('This chat has no history to read.')
        match await history.payload(message_id):
            case StickerPayload(content=Sticker() as s):
                return s
            case _:
                raise ValueError(f'Message {message_id} has no sticker.')

    async def note(s: Sticker, text: str) -> ToolResult:
        if s.set_name is None:
            raise ValueError('The sticker belongs to no pack.')
        if not text:
            if not db.delete_ai_sticker_note(s.file_unique_id, agent):
                return error('You have no note on the sticker.')
            return {'content': [{'type': 'text', 'text': 'Deleted your note.'}]}
        db.set_ai_sticker_note(s.file_unique_id, s.set_name, agent, int(time.time()), text)
        noted = 'Noted.' if agent is None else f'Noted as agent {agent_id(agent)}.'
        return {'content': [{'type': 'text', 'text': noted}]}

    @tool(
        'stickers',
        'Without arguments, list the sticker packs that you saved. With the `name` of a '
        'pack, as in the `<pack>/<number>` of a sticker, list its stickers and show them '
        'as a grid of images, or only list them with `text_only`. With `save`, save the pack when '
        'it is true, or remove it from the saved packs when it is false, without showing '
        'it. With a '
        '`note` and either a `sticker` as `<pack>/<number>` or the `message_id` of a '
        'message with a sticker, write your note that describes the sticker, which will '
        'appear wherever the sticker does, beside its emoji, and in place of your earlier one, '
        'or delete it with an empty `note`, and with a `query`, find the notes that hold it.',
        StickersArgs,
    )
    async def stickers(args: StickersArgs) -> ToolResult:
        match args:
            case {'note': str(text), 'sticker': str(address)} if len(args) == 2:
                return await note((await sticker(address)).content, text)
            case {'note': str(text), 'message_id': int(id)} if len(args) == 2:
                return await note(await of_message(id), text)
            case {'query': str(query)} if len(args) == 1:
                return await _noted(query)
            case {'name': str(name)} if args.keys() <= {'name', 'text_only'}:
                s = await bot.get_sticker_set(name)
                return await _show(cwd, s, grid=not args.get('text_only'))
            case {'name': str(name), 'save': True} if len(args) == 2:
                s = await bot.get_sticker_set(name)
                if not db.add_ai_sticker_pack(s.name):
                    return error(f'{s.name} is already saved.')
                return {'content': [{'type': 'text', 'text': f'Saved {visible(s.title)}.'}]}
            case {'name': str(name), 'save': False} if len(args) == 2:
                if not db.delete_ai_sticker_pack(name):
                    return error(f'{name} is not saved.')
                return {'content': [{'type': 'text', 'text': f'Removed {name}.'}]}
            case _ if not args:
                return await _saved()
            case _:
                return error(
                    'Give nothing, a `name` with an optional `text_only` or `save`, a `note` '
                    'with a `sticker` or a `message_id`, or a `query`.'
                )

    return stickers
