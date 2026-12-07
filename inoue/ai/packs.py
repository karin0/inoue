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

from . import tool_socket
from .chat_tools import IMAGE_SIDE, AgentKey, Ref, ToolResult, error, image, stamp

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from claude_agent_sdk import SdkMcpTool
    from telegram import StickerSet

    from .chat_tools import Fields, History
    from .known import Known

GRID_DIR = Path('assets/ai_stickers')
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


def _note(at: int | None, text: str) -> Fields:
    note: Fields = {'note': text}
    if at is not None:
        note['noted_at'] = _noted_at(at)
    return note


def _noted_at(at: int) -> str:
    return stamp(datetime.fromtimestamp(at))


def notes(file_unique_ids: Iterable[str], reader: AgentKey | None) -> dict[str, Fields]:
    '''The fields that show `reader`, an agent or None for a session without
    one, its own note on each sticker of `file_unique_ids` that has one.'''
    return {
        id: _note(*note) for id, note in db.ai_sticker_notes_of(file_unique_ids, reader).items()
    }


async def unheld_note(
    address: str, s: Sticker, reader: AgentKey | None, known: Callable[[], Awaitable[Known]]
) -> Fields:
    '''The note of `reader` on the sticker `s` at `address`, beside the address,
    unless the sticker has none or the context holds it last at `address`.'''
    if (note := notes((s.file_unique_id,), reader).get(s.file_unique_id)) is None:
        return {}
    if not tool_socket.FROM_COMMAND.get() and (await known()).holds_note(address, note):
        return {}
    return {'sticker': address} | note


def place(name: str, number: int | None, noted: Fields) -> Fields:
    '''The address of the sticker numbered `number` in the pack `name`, or the
    pack alone without the number, with the fields of `notes` for the sticker.'''
    address: Fields = {'sticker': f'{name}/{number}'} if number is not None else {'pack': name}
    return address | noted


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


async def _grid_of(s: StickerSet) -> bytes:
    # A pack's stickers can change, and the file name changes with them.
    digest = hashlib.sha256(' '.join(x.file_unique_id for x in s.stickers).encode()).hexdigest()
    cell = _cell(len(s.stickers))
    path = GRID_DIR / f'{s.name}-{cell}-{digest[:16]}.jpg'
    if path.exists():
        data = path.read_bytes()
    else:
        thumbnails = await asyncio.gather(*map(_thumbnail, s.stickers))
        data = await asyncio.to_thread(_grid, thumbnails, cell)
        GRID_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


async def _show(
    s: StickerSet,
    reader: AgentKey | None,
    known: Callable[[], Awaitable[Known]],
    *,
    grid: bool,
) -> ToolResult:
    noted = notes((x.file_unique_id for x in s.stickers), reader)
    entries: list[Fields] = [
        {'number': i, 'emoji': x.emoji, **noted.get(x.file_unique_id, {})}
        for i, x in enumerate(s.stickers)
    ]
    listing: Fields = {'pack': s.name, 'title': visible(s.title), 'stickers': entries}
    if not tool_socket.FROM_COMMAND.get():
        listing = (await known()).unnoted(listing)
    content = [{'type': 'text', 'text': json.dumps(listing, ensure_ascii=False)}]
    if grid:
        content += image(await _grid_of(s), 'image/jpeg')['content']
    return {'content': content}


async def _saved() -> ToolResult:
    async def entry(name: str) -> dict[str, str]:
        try:
            return {'name': name, 'title': visible((await bot.get_sticker_set(name)).title)}
        except TelegramError as e:
            return {'name': name, 'error': str(e)}

    entries = await asyncio.gather(*map(entry, db.ai_sticker_packs()))
    return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}


async def _noted(query: str, reader: AgentKey | None) -> ToolResult:
    found = db.ai_sticker_notes(query, reader)

    async def pack(name: str) -> StickerSet | TelegramError:
        try:
            return await bot.get_sticker_set(name)
        except TelegramError as e:
            return e

    names = list({name: None for _, name, *_ in found})
    packs = dict(zip(names, await asyncio.gather(*map(pack, names)), strict=True))
    entries: list[Fields] = []
    for unique_id, name, at, text in found:
        note = _note(at, text)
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


def stickers_tool(
    history: History | None, agent: AgentKey | None, known: Callable[[], Awaitable[Known]]
) -> SdkMcpTool[StickersArgs]:
    '''The stickers tool, whose notes `agent` writes and reads as `notes`
    shows them, which is None for a session without an agent, and whose
    listing of a pack leaves out the notes that the context `known` holds.'''

    async def of_message(message_id: int) -> Sticker:
        if history is None:
            raise ValueError('This chat has no history to read.')
        match await history.payload(Ref(message_id)):
            case StickerPayload(content=Sticker() as s):
                return s
            case _:
                raise ValueError(f'Message {message_id} has no sticker.')

    async def note(s: Sticker, text: str, address: str | None) -> ToolResult:
        '''Writes the note `text` on `s`, the sticker at `address`, or at the
        place in its pack that Telegram gives when `address` is None.'''
        if (name := s.set_name) is None:
            raise ValueError('The sticker belongs to no pack.')
        if not text:
            if not db.delete_ai_sticker_note(s.file_unique_id, agent):
                return error('You have no note on the sticker.')
            return {'content': [{'type': 'text', 'text': 'Deleted your note.'}]}
        if address is None:
            stickers = (await bot.get_sticker_set(name)).stickers
            number = next(
                (i for i, x in enumerate(stickers) if x.file_unique_id == s.file_unique_id), None
            )
        else:
            # Telegram takes the name of a pack in any case and the number with
            # leading zeros, which a prompt writes as neither.
            number = int(address.rpartition('/')[2])
        placed = place(name, number, {})
        at = int(time.time())
        db.set_ai_sticker_note(s.file_unique_id, name, agent, at, text)
        # The call holds the text, so the result adds only the address and the
        # time that the note appears with.
        written = placed | {'noted_at': _noted_at(at)}
        return {'content': [{'type': 'text', 'text': json.dumps(written, ensure_ascii=False)}]}

    async def read(address: str) -> ToolResult:
        s = (await sticker(address)).content
        noted = notes((s.file_unique_id,), agent).get(s.file_unique_id, {})
        entry = {'sticker': address, 'emoji': s.emoji, **noted}
        return {'content': [{'type': 'text', 'text': json.dumps(entry, ensure_ascii=False)}]}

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
        'or delete it with an empty `note`. With a `sticker` alone, read your note on it, '
        'and with a `query`, find the notes that hold it.',
        StickersArgs,
    )
    async def stickers(args: StickersArgs) -> ToolResult:
        match args:
            case {'note': str(text), 'sticker': str(address)} if len(args) == 2:
                return await note((await sticker(address)).content, text, address)
            case {'note': str(text), 'message_id': int(id)} if len(args) == 2:
                return await note(await of_message(id), text, None)
            case {'sticker': str(address)} if len(args) == 1:
                return await read(address)
            case {'query': str(query)} if len(args) == 1:
                return await _noted(query, agent)
            case {'name': str(name)} if args.keys() <= {'name', 'text_only'}:
                s = await bot.get_sticker_set(name)
                return await _show(s, agent, known, grid=not args.get('text_only'))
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
                    'with a `sticker` or a `message_id`, a `sticker` alone, or a `query`.'
                )

    return stickers
