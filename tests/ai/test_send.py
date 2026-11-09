import json

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from telegram import Chat, Message, Sticker, StickerSet

from bot import (
    AudioPayload,
    DocumentPayload,
    MediaPayload,
    PhotoPayload,
    StickerPayload,
    VideoPayload,
)
from inoue.ai import packs, send
from inoue.ai.send import payload, react_tool, send_tool

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping


def sticker(i: int) -> Sticker:
    return Sticker(f'f{i}', f'u{i}', 512, 512, False, False, Sticker.REGULAR)


PACK = StickerSet('cats_by_bot', 'Cats', (sticker(0), sticker(1)), Sticker.REGULAR)


@pytest.mark.parametrize(
    ('name', 'kind'),
    [
        ('a.jpg', PhotoPayload),
        ('a.png', PhotoPayload),
        ('a.webp', StickerPayload),
        ('a.mp4', VideoPayload),
        ('a.mp3', AudioPayload),
        ('a.gif', DocumentPayload),
        ('a', DocumentPayload),
    ],
)
def test_a_file_is_sent_as_the_media_its_type_shows(name: str, kind: type):
    assert type(payload(Path(name))) is kind


def attacher() -> tuple[
    list[MediaPayload], Callable[[Mapping[str, object], MediaPayload], Awaitable[Message | None]]
]:
    attached: list[MediaPayload] = []

    async def attach(_args: Mapping[str, object], media: MediaPayload) -> None:
        attached.append(media)

    return attached, attach


async def test_send_reaches_outside_the_directory_only_in_a_turn_with_the_shell(tmp_path: Path):
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    (cwd / 'a.png').write_bytes(b'png')
    outside = tmp_path / 'b.png'
    outside.write_bytes(b'png')
    (cwd / 'link.png').symlink_to(outside)
    allowed = False
    attached, attach = attacher()
    tool = send_tool(str(cwd), 42, None, lambda: allowed, attach, AsyncMock())
    assert not (await tool.handler({'path': 'a.png'})).get('is_error')
    for path in (str(outside), 'link.png', '../b.png'):
        with pytest.raises(ValueError, match='only a file in your working directory'):
            await tool.handler({'path': path})
    assert [m.content for m in attached] == [cwd / 'a.png']

    allowed = True
    # The Bot API returns no message for an edit of an inline message.
    result = await tool.handler({'path': str(outside)})
    assert result['content'][0]['text'] == 'Edited into the inline message.'
    assert not (await tool.handler({'path': 'link.png'})).get('is_error')
    assert [m.content for m in attached] == [cwd / 'a.png', outside, cwd / 'link.png']


async def test_send_writes_the_home_directory_as_a_tilde(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('HOME', str(tmp_path))
    tool = send_tool(str(tmp_path / 'cwd'), 42, None, lambda: True, AsyncMock(), AsyncMock())
    with pytest.raises(ValueError, match=r'^No file at ~/a\.png\.$'):
        await tool.handler({'path': '~/a.png'})


async def test_send_rejects_a_file_over_the_upload_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(send, 'UPLOAD_LIMIT', 2)
    (tmp_path / 'a').write_bytes(b'abc')
    attached, attach = attacher()
    tool = send_tool(str(tmp_path), 42, None, lambda: True, attach, AsyncMock())
    with pytest.raises(ValueError, match='over the limit'):
        await tool.handler({'path': 'a'})
    assert attached == []


@pytest.mark.parametrize(
    'args', [{}, {'path': 'a.png', 'sticker': 'cats_by_bot/0'}, {'path': 'a.png', 'markdown': 'a'}]
)
async def test_send_takes_exactly_one_source(tmp_path: Path, args: send.SendArgs):
    attached, attach = attacher()
    tool = send_tool(str(tmp_path), 42, None, lambda: True, attach, AsyncMock())
    assert (await tool.handler(args))['is_error']
    assert attached == []


async def test_send_sends_markdown_as_a_rich_message_and_only_marks_its_rich_form(
    tmp_path: Path,
):
    sent = Message(
        7,
        datetime(2026, 11, 7, tzinfo=UTC),
        Chat(42, Chat.PRIVATE),
        api_kwargs={'rich_message': {'blocks': [{'type': 'paragraph', 'text': '1'}]}},
    )
    rich = AsyncMock(return_value=sent)
    attached, attach = attacher()
    args: send.SendArgs = {'markdown': '| a |\n|---|\n| 1 |'}
    result = await send_tool(str(tmp_path), 42, None, lambda: True, attach, rich).handler(args)
    assert json.loads(result['content'][0]['text']) == {
        'id': 7,
        'from': {'name': '?'},
        'rich': True,
    }
    rich.assert_awaited_once_with(args, args['markdown'])
    assert attached == []


async def test_send_takes_the_media_of_a_message_from_the_history(tmp_path: Path):
    history = AsyncMock()
    history.payload.return_value = media = PhotoPayload('f')
    attached, attach = attacher()
    tool = send_tool(str(tmp_path), 42, history, lambda: True, attach, AsyncMock())
    assert not (await tool.handler({'message_id': 3})).get('is_error')
    history.payload.assert_awaited_once_with(3)
    assert attached == [media]

    tool = send_tool(str(tmp_path), 42, None, lambda: True, attach, AsyncMock())
    assert (await tool.handler({'message_id': 3}))['is_error']
    assert attached == [media]


async def test_send_takes_a_sticker_of_a_pack_by_its_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    get = AsyncMock(return_value=PACK)
    monkeypatch.setattr(packs.bot, 'get_sticker_set', get)
    attached, attach = attacher()
    tool = send_tool(str(tmp_path), 42, None, lambda: True, attach, AsyncMock())
    assert not (await tool.handler({'sticker': 'cats_by_bot/1'})).get('is_error')
    get.assert_awaited_once_with('cats_by_bot')
    (media,) = attached
    assert isinstance(media, StickerPayload)
    assert media.content is PACK.stickers[1]
    for address in ('cats_by_bot/2', 'cats_by_bot/-1', 'cats_by_bot/x', 'cats_by_bot'):
        with pytest.raises(ValueError, match='No sticker'):
            await tool.handler({'sticker': address})


async def test_react_takes_only_the_emoji_that_telegram_takes():
    react = AsyncMock()
    handler = react_tool(42, react, agents=False).handler
    result = await handler({'emoji': 'x'})
    assert result['is_error']
    assert '👍' in result['content'][0]['text']
    react.assert_not_called()
    await handler({'message_id': 3, 'emoji': '👍'})
    await handler({})
    assert [c.args for c in react.call_args_list] == [(3, '👍'), (None, None)]
