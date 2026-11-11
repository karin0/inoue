from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Chat, Message, MessageEntity, PhotoSize, Sticker
from telegram.constants import MessageLimit
from telegram.error import TimedOut

from bot import PhotoPayload, StickerPayload, VoicePayload, env, inline_responder, payload
from bot.inline_responder import InlineResponder

BOLD = (MessageEntity(MessageEntity.BOLD, 0, 4),)


@pytest.fixture
def answer(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    answer = AsyncMock(return_value=MagicMock(inline_message_id='inline'))
    monkeypatch.setattr(inline_responder.bot, 'answer_guest_query', answer)
    return answer


CHAT = Chat(1, Chat.PRIVATE)


def stage(monkeypatch: pytest.MonkeyPatch, staged: Message) -> None:
    monkeypatch.setattr(
        type(env.driver), 'stage_message', staticmethod(AsyncMock(return_value=staged))
    )


async def test_a_copied_text_keeps_its_formatting(
    monkeypatch: pytest.MonkeyPatch, answer: AsyncMock
):
    stage(monkeypatch, Message(1, datetime.now(UTC), CHAT, text='bold text', entities=BOLD))
    await InlineResponder(MagicMock(guest_query_id='guest')).reply_copy(1, 1)
    (call,) = answer.await_args_list
    content = call.args[1].input_message_content
    assert (content.message_text, content.parse_mode) == ('<b>bold</b> text', 'HTML')


async def test_a_copied_caption_keeps_its_formatting(
    monkeypatch: pytest.MonkeyPatch, answer: AsyncMock
):
    photo = (PhotoSize('file', 'unique', 1, 1),)
    staged = Message(
        1, datetime.now(UTC), CHAT, photo=photo, caption='bold text', caption_entities=BOLD
    )
    stage(monkeypatch, staged)
    await InlineResponder(MagicMock(guest_query_id='guest')).reply_copy(1, 1)
    (call,) = answer.await_args_list
    result = call.args[1]
    assert (result.caption, result.parse_mode) == ('<b>bold</b> text', 'HTML')


@pytest.fixture
def edit(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    edit = AsyncMock(return_value=True)
    monkeypatch.setattr(inline_responder.bot, 'edit_message_text', edit)
    return edit


async def test_a_reply_that_telegram_fails_to_take_leaves_the_fragments_for_a_second_try(
    answer: AsyncMock, edit: AsyncMock
):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('one')
    edit.side_effect = TimedOut()
    with pytest.raises(TimedOut):
        await rs.reply('two')
    edit.side_effect = None
    await rs.reply('two')
    assert edit.call_args.args[0] == 'one\n\ntwo'


async def test_a_deleted_fragment_leaves_the_others(answer: AsyncMock, edit: AsyncMock):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    status = await rs.reply('…')
    assert answer.call_args.args[1].input_message_content.message_text == '…'
    await rs.reply('a')
    assert edit.call_args.args[0] == '…\n\na'
    assert await status.delete()
    assert edit.call_args.args[0] == 'a'


async def test_the_only_fragment_with_text_stays(answer: AsyncMock, edit: AsyncMock):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    status = await rs.reply('…')
    await rs.reply('')
    assert not await status.delete()
    edit.assert_not_awaited()


async def test_a_long_plain_text_is_cut_to_the_limit_of_a_message(
    answer: AsyncMock, edit: AsyncMock
):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('a' * 3000)
    await rs.reply('b' * 3000)
    assert len(edit.call_args.args[0]) == MessageLimit.MAX_TEXT_LENGTH


async def test_media_without_input_media_reaches_only_the_answer_to_a_guest(
    monkeypatch: pytest.MonkeyPatch, answer: AsyncMock
):
    monkeypatch.setattr(inline_responder.bot, 'edit_message_media', edit := AsyncMock())
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    voice, photo = VoicePayload('v'), PhotoPayload(Path('a.png'))
    assert rs.takes_media(voice)
    await rs.reply('…')
    assert not rs.takes_media(voice)
    with pytest.raises(TypeError, match='No InputMedia'):
        await rs.reply(media=voice)
    assert rs.takes_media(photo)

    # An edit of an inline message carries the staged file.
    staged = Message(1, datetime.now(UTC), CHAT, photo=(PhotoSize('file', 'unique', 1, 1),))
    stage_media = AsyncMock(return_value=staged)
    monkeypatch.setattr(type(env.driver), 'stage_media', staticmethod(stage_media))
    await rs.reply(media=photo)
    assert stage_media.call_args.args == (photo,)
    assert edit.call_args.args[0].media == 'file'
    assert not rs.takes_media(photo)


async def test_an_inline_message_shows_a_sticker_as_a_photo(
    monkeypatch: pytest.MonkeyPatch, answer: AsyncMock
):
    monkeypatch.setattr(inline_responder.bot, 'edit_message_media', edit := AsyncMock())
    monkeypatch.setattr(payload, 'download', AsyncMock(return_value=b'webp'))
    staged = Message(1, datetime.now(UTC), CHAT, photo=(PhotoSize('file', 'unique', 1, 1),))
    stage_media = AsyncMock(return_value=staged)
    monkeypatch.setattr(type(env.driver), 'stage_media', staticmethod(stage_media))
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('…')
    sticker = StickerPayload(Sticker('s', 'u', 512, 512, False, False, Sticker.REGULAR))
    assert rs.takes_media(sticker)
    await rs.reply(media=sticker)
    (photo,) = stage_media.call_args.args
    assert (type(photo), photo.content) == (PhotoPayload, b'webp')
    assert edit.call_args.args[0].media == 'file'
