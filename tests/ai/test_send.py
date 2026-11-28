import json

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast, get_type_hints
from unittest.mock import AsyncMock

import pytest

from telegram import Chat, Dice, Message, Sticker, StickerSet
from telegram.constants import DiceEmoji

from bot import (
    AudioPayload,
    DocumentPayload,
    MediaPayload,
    PhotoPayload,
    StickerPayload,
    VideoPayload,
)
from inoue.ai import packs, send
from inoue.ai.chat_tools import AgentKey
from inoue.ai.send import AgentSends, payload, react_tool, send_tool

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

REFUSED_TO = 'With `to`, give `text` alone or one of `path`, `message_id`, `sticker` and `dice`.'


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
    list[MediaPayload],
    Callable[[Mapping[str, object], MediaPayload, str | None], Awaitable[Message | None]],
]:
    attached: list[MediaPayload] = []

    async def attach(_args: Mapping[str, object], media: MediaPayload, _: str | None) -> None:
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
    tool = send_tool(
        str(cwd),
        42,
        None,
        lambda: allowed,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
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


async def test_send_with_to_forwards_a_text_alone_or_a_media_but_no_dice_or_widget(
    tmp_path: Path,
):
    (tmp_path / 'a.png').write_bytes(b'png')
    # An agent of another bot gets no message of this bot.
    forward = AsyncMock(return_value=None)
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), AsyncMock(), forward),
    )
    calls: list[dict[str, object]] = [
        {'to': 'claw', 'text': 'hi'},
        {'to': 'claw', 'path': 'a.png', 'text': 'look'},
        {'to': 'claw', 'text': ' '},
        {'to': 'claw', 'text': 'a' * 4097},
        {'to': 'claw', 'path': 'a.png', 'text': 'a' * 1025},
        {'to': 'claw', 'dice': '🎲'},
        {'to': 'claw', 'widget': {'path': 'a.png'}},
        {'to': 'claw'},
    ]
    shown = [await tool.handler(cast('send.AgentSendArgs', args)) for args in calls]
    assert [(r.get('is_error', False), r['content'][0]['text']) for r in shown] == [
        (False, 'Sent to claw.'),
        (False, 'Sent to claw.'),
        (True, '`text` is empty.'),
        (True, 'The `text` has 4097 characters, over the limit of 4096.'),
        (True, 'The `text` has 1025 characters, over the limit of 1024.'),
        (False, 'Sent to claw.'),
        *[(True, REFUSED_TO)] * 2,
    ]
    (text, media, dice) = forward.await_args_list
    assert dice.args[1:] == ('claw', DiceEmoji.DICE, None)
    assert text.args[1:] == ('claw', None, 'hi')
    assert (media.args[1], media.args[2].content, media.args[3]) == (
        'claw',
        tmp_path / 'a.png',
        'look',
    )


async def test_send_writes_the_home_directory_as_a_tilde(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('HOME', str(tmp_path))
    tool = send_tool(
        str(tmp_path / 'cwd'),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=None,
    )
    with pytest.raises(ValueError, match=r'^No file at ~/a\.png\.$'):
        await tool.handler({'path': '~/a.png'})


async def test_send_rejects_a_file_over_the_upload_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(send, 'UPLOAD_LIMIT', 2)
    (tmp_path / 'a').write_bytes(b'abc')
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
    with pytest.raises(ValueError, match='over the limit'):
        await tool.handler({'path': 'a'})
    assert attached == []


@pytest.mark.parametrize(
    'args', [{}, {'path': 'a.png', 'sticker': 'cats_by_bot/0'}, {'path': 'a.png', 'dice': '🎲'}]
)
async def test_send_takes_exactly_one_source(tmp_path: Path, args: send.AgentSendArgs):
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
    assert (await tool.handler(args))['is_error']
    assert attached == []


async def test_send_rolls_a_dice_and_shows_its_value(tmp_path: Path):
    sent = Message(
        7,
        datetime(2026, 11, 7, tzinfo=UTC),
        Chat(42, Chat.PRIVATE),
        dice=Dice(4, '🎯'),
    )
    dice = AsyncMock(return_value=sent)
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=dice,
        agent=None,
    )
    args: send.AgentSendArgs = {'dice': '🎯'}
    result = await tool.handler(args)
    assert json.loads(result['content'][0]['text']) == {
        'id': 7,
        'from': {'name': '?'},
        'dice': {'emoji': '🎯', 'value': 4},
    }
    dice.assert_awaited_once_with(args, '🎯')
    assert attached == []


async def test_send_rolls_only_the_emoji_of_a_dice(tmp_path: Path):
    dice = AsyncMock()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=dice,
        agent=None,
    )
    result = await tool.handler({'dice': '🐱'})
    assert result['is_error']
    assert '🎲 🎯 🏀 ⚽ 🎰 🎳' in result['content'][0]['text']
    dice.assert_not_awaited()


async def test_send_takes_the_media_of_a_message_from_the_history(tmp_path: Path):
    history = AsyncMock()
    history.payload.return_value = media = PhotoPayload('f')
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        history,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
    assert not (await tool.handler({'message_id': 3})).get('is_error')
    history.payload.assert_awaited_once_with(3)
    assert attached == [media]

    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
    assert (await tool.handler({'message_id': 3}))['is_error']
    assert attached == [media]


async def test_send_rolls_the_dice_of_a_message_again(tmp_path: Path):
    history = AsyncMock()
    history.payload.return_value = Dice(2, '🏀')
    sent = Message(7, datetime(2026, 11, 7, tzinfo=UTC), Chat(42, Chat.PRIVATE), dice=Dice(5, '🏀'))
    dice = AsyncMock(return_value=sent)
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        history,
        lambda: True,
        deliver=attach,
        dice=dice,
        agent=None,
    )
    args: send.AgentSendArgs = {'message_id': 3}
    result = await tool.handler(args)
    assert json.loads(result['content'][0]['text'])['dice'] == {'emoji': '🏀', 'value': 5}
    dice.assert_awaited_once_with(args, '🏀')
    assert attached == []


async def test_send_takes_a_sticker_of_a_pack_by_its_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    get = AsyncMock(return_value=PACK)
    monkeypatch.setattr(packs.bot, 'get_sticker_set', get)
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=None,
    )
    assert not (await tool.handler({'sticker': 'cats_by_bot/1'})).get('is_error')
    get.assert_awaited_once_with('cats_by_bot')
    (media,) = attached
    assert isinstance(media, StickerPayload)
    assert media.content is PACK.stickers[1]
    for address in ('cats_by_bot/2', 'cats_by_bot/-1', 'cats_by_bot/x', 'cats_by_bot'):
        with pytest.raises(ValueError, match='No sticker'):
            await tool.handler({'sticker': address})


async def test_send_gives_a_file_or_a_widget_its_text_as_the_caption(tmp_path: Path):
    (tmp_path / 'a.png').write_bytes(b'png')
    (tmp_path / 'a.webp').write_bytes(b'webp')
    (tmp_path / 'a.html').write_text('<p>a</p>')
    sent = Message(7, datetime(2026, 11, 11, tzinfo=UTC), Chat(42, Chat.PRIVATE), caption='c')
    deliver = AsyncMock(return_value=sent)
    widget = AsyncMock(return_value=sent)
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=deliver,
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    result = await tool.handler({'path': 'a.png', 'text': 'c'})
    assert json.loads(result['content'][0]['text'])['text'] == 'c'
    [(_, media, caption)] = [c.args for c in deliver.await_args_list]
    assert (media.content, caption) == (tmp_path / 'a.png', 'c')
    args: send.AgentSendArgs = {'widget': {'path': 'a.html'}, 'text': 'c'}
    await tool.handler(args)
    widget.assert_awaited_once_with(args, '<p>a</p>', None, 'c', None)
    assert (await tool.handler({'path': 'a.webp', 'text': 'c'}))['is_error']
    assert (await tool.handler({'sticker': 'cats_by_bot/1', 'text': 'c'}))['is_error']
    assert deliver.await_count == 1
    # Telegram counts the code points of a caption.
    await tool.handler({'path': 'a.png', 'text': '\U0001d400' * 1024})
    assert deliver.await_count == 2
    result = await tool.handler({'path': 'a.png', 'text': 'c' * 1025})
    assert result['content'][0]['text'] == 'The `text` has 1025 characters, over the limit of 1024.'
    assert (await tool.handler({'widget': {'path': 'a.html'}, 'text': 'c' * 1025}))['is_error']
    assert (deliver.await_count, widget.await_count) == (2, 1)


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


async def test_send_sends_an_html_file_as_a_widget_and_shows_only_its_data(tmp_path: Path):
    (tmp_path / 'a.html').write_text('<p>a</p>')
    sent = Message(
        7,
        datetime(2026, 11, 11, tzinfo=UTC),
        Chat(42, Chat.PRIVATE),
        api_kwargs={'widget': {'html': '<p>a</p>', 'chat_data': '{"n":1}'}},
    )
    widget = AsyncMock(return_value=sent)
    attached, attach = attacher()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=attach,
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    args: send.AgentSendArgs = {'widget': {'path': 'a.html', 'data': '{"n":1}'}}
    result = await tool.handler(args)
    assert json.loads(result['content'][0]['text']) == {
        'id': 7,
        'from': {'name': '?'},
        'widget': {'data': '{"n":1}'},
    }
    widget.assert_awaited_once_with(args, '<p>a</p>', '{"n":1}', None, None)
    assert attached == []


async def test_send_gives_a_widget_the_absolute_path_of_its_executable_on_request(tmp_path: Path):
    (tmp_path / 'a.html').write_text('<p>a</p>')
    (handler := tmp_path / 'h').write_text('#!/bin/sh\n')
    handler.chmod(0o755)
    widget = AsyncMock(return_value=None)
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    args: send.AgentSendArgs = {'widget': {'path': 'a.html', 'on_request': 'h'}}
    await tool.handler(args)
    widget.assert_awaited_once_with(args, '<p>a</p>', None, None, str(handler))


async def test_send_takes_on_request_only_of_an_executable_in_a_turn_that_allows_the_shell(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    (tmp_path / 'a.html').write_text('<p>a</p>')
    (handler := tmp_path / 'h').write_text('#!/bin/sh\n')
    widget = AsyncMock()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    with pytest.raises(ValueError, match=r'^No executable file at'):
        await tool.handler({'widget': {'path': 'a.html', 'on_request': 'h'}})
    handler.chmod(0o755)
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: False,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    with pytest.raises(ValueError, match='Shell commands are not allowed'):
        await tool.handler({'widget': {'path': 'a.html', 'on_request': 'h'}})
    assert 'refused: on_request h' in caplog.text
    widget.assert_not_awaited()


async def test_send_reads_a_widget_only_from_a_file_that_it_reaches(tmp_path: Path):
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    (tmp_path / 'b.html').write_text('<p>b</p>')
    widget = AsyncMock()
    tool = send_tool(
        str(cwd),
        42,
        None,
        lambda: False,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    with pytest.raises(ValueError, match=r'^No file at'):
        await tool.handler({'widget': {'path': 'a.html'}})
    with pytest.raises(ValueError, match='only a file in your working directory'):
        await tool.handler({'widget': {'path': '../b.html'}})
    widget.assert_not_awaited()


async def test_only_a_send_tool_given_a_sender_of_widgets_takes_a_widget(tmp_path: Path):
    (tmp_path / 'a.html').write_text('<p>a</p>')
    plain = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=None,
    )
    assert 'widget' not in get_type_hints(plain.input_schema)
    assert 'docs widget' not in plain.description
    assert (await plain.handler({'widget': {'path': 'a.html'}}))['is_error']

    widget = AsyncMock()
    tool = send_tool(
        str(tmp_path),
        42,
        None,
        lambda: True,
        deliver=AsyncMock(),
        dice=AsyncMock(),
        agent=AgentSends(AgentKey(3), widget, AsyncMock()),
    )
    assert 'widget' in get_type_hints(tool.input_schema)
    assert '`inoue docs widget`' in tool.description
