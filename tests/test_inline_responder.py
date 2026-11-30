from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import (
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    PhotoSize,
    Sticker,
)
from telegram.constants import MessageLimit
from telegram.error import TimedOut

from bot import PhotoPayload, StickerPayload, VoicePayload, env, inline_responder, payload
from bot.inline_responder import InlineResponder
from bot.text import rich_escape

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


async def test_a_reply_to_a_guest_message_gives_the_id_of_the_answer_in_the_chat(
    answer: AsyncMock,
):
    # 20 bytes whose second 32-bit field is 7.
    answer.return_value.inline_message_id = 'BQAAAAcAAAAqAAAA-f________8'
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    assert (await rs.reply('a')).get_message_id() == 7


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


async def test_a_sticker_that_answers_a_guest_takes_no_text(answer: AsyncMock, edit: AsyncMock):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    sticker = StickerPayload(Sticker('s', 'u', 512, 512, False, False, Sticker.REGULAR))
    handle = await rs.reply(media=sticker)
    assert answer.call_args.args[1].sticker_file_id == 's'
    with pytest.raises(TypeError, match='sticker'):
        await rs.reply('text')
    with pytest.raises(TypeError, match='sticker'):
        await handle.edit_text('text')
    with pytest.raises(TypeError, match='sticker'):
        await handle.edit('text')
    edit.assert_not_called()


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


@pytest.fixture
def edit_rich(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    edit_rich = AsyncMock()
    monkeypatch.setattr(inline_responder, 'edit_rich', edit_rich)
    return edit_rich


def test_plain_text_escaped_for_a_rich_message_keeps_its_characters_lines_and_spaces():
    assert rich_escape('# a_b *c* <d> & $e$\n1. f') == (
        '\\# a\\_b \\*c\\* &lt;d\\> &amp; \\$e\\$  \n1\\. f'
    )
    assert rich_escape('    a   b\n  c') == '\xa0\xa0\xa0\xa0a \xa0\xa0b  \n\xa0\xa0c'


async def test_a_rich_reply_makes_the_whole_message_rich_with_the_other_texts_escaped(
    answer: AsyncMock, edit: AsyncMock, edit_rich: AsyncMock
):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    markup = InlineKeyboardMarkup.from_button(InlineKeyboardButton('b', callback_data='b'))
    status = await rs.reply('…')
    await rs.reply('1. a', reply_markup=markup)
    assert rs.takes_rich()
    await rs.reply_rich('# b')
    edit_rich.assert_awaited_with(
        None, None, 'inline', '…\n\n1\\. a\n\n# b', html=False, reply_markup=markup
    )
    await rs.reply('c*')
    assert edit_rich.call_args.args[3] == '…\n\n1\\. a\n\n# b\n\nc\\*'
    assert await status.delete()
    assert edit_rich.call_args.args[3] == '1\\. a\n\n# b\n\nc\\*'
    assert len(edit.await_args_list) == 1


async def test_a_rich_reply_answers_a_guest_message_with_a_rich_result(answer: AsyncMock):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply_rich('# a')
    result = answer.call_args.args[1].to_dict()
    assert result['input_message_content'] == {'rich_message': {'markdown': '# a'}}


QUOTE = ({'type': 'expandable_blockquote', 'blocks': [{'type': 'paragraph', 'text': 'a'}]},)


async def test_rich_blocks_answer_a_guest_message_and_take_nothing_more(
    answer: AsyncMock, edit_rich: AsyncMock
):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    assert rs.takes_rich_blocks()
    handle = await rs.reply_rich_blocks(QUOTE)
    assert handle.get_message_key() == 'inline'
    result = answer.call_args.args[1].to_dict()
    assert result['input_message_content'] == {'rich_message': {'blocks': QUOTE}}
    assert result['title'] == 'a'
    assert not rs.takes_rich()
    assert not rs.takes_rich_blocks()
    with pytest.raises(TypeError, match='blocks'):
        await rs.reply('b')

    # Blocks replace an inline message whole, and follow no other reply.
    rs = InlineResponder('inline')
    await rs.reply_rich_blocks(QUOTE)
    edit_rich.assert_awaited_once_with(None, None, 'inline', QUOTE, html=False, reply_markup=None)
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('…')
    assert not rs.takes_rich_blocks()


async def test_a_rich_message_and_a_media_exclude_each_other(
    monkeypatch: pytest.MonkeyPatch, answer: AsyncMock, edit_rich: AsyncMock
):
    monkeypatch.setattr(inline_responder.bot, 'edit_message_media', AsyncMock())
    photo = PhotoPayload(Path('a.png'))
    staged = Message(1, datetime.now(UTC), CHAT, photo=(PhotoSize('file', 'unique', 1, 1),))
    monkeypatch.setattr(
        type(env.driver), 'stage_media', staticmethod(AsyncMock(return_value=staged))
    )
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('…')
    await rs.reply(media=photo)
    assert not rs.takes_rich()
    with pytest.raises(TypeError, match='rich'):
        await rs.reply_rich('# a')

    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply_rich('# a')
    assert not rs.takes_media(photo)
    with pytest.raises(TypeError, match='rich'):
        await rs.reply(media=photo)


async def test_a_rich_message_and_a_text_with_a_parse_mode_exclude_each_other(
    answer: AsyncMock, edit: AsyncMock, edit_rich: AsyncMock
):
    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    await rs.reply('<b>a</b>', 'HTML')
    assert not rs.takes_rich()

    rs = InlineResponder(MagicMock(guest_query_id='guest'))
    handle = await rs.reply('…')
    await rs.reply_rich('# a')
    with pytest.raises(TypeError, match='rich'):
        await rs.reply('<b>a</b>', 'HTML')
    with pytest.raises(TypeError, match='rich'):
        await handle.edit_text('<b>a</b>', 'HTML')
    assert edit_rich.call_args.args[3] == '…\n\n# a'
