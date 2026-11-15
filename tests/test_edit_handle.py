import struct

from base64 import urlsafe_b64encode
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Message
from telegram.error import BadRequest

from bot import message_responder
from bot.message_responder import InlineMessageEditHandle, MessageEditHandle


@pytest.fixture
def bot(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    bot = MagicMock(name='bot')
    monkeypatch.setattr(message_responder, 'bot', bot)
    return bot


async def test_chat_handle_returns_the_edited_message(bot: MagicMock):
    edited = MagicMock(spec=Message)
    bot.edit_message_text = AsyncMock(return_value=edited)
    assert await MessageEditHandle(1, 2).edit_text('hi') is edited
    bot.edit_message_text.assert_awaited_once()
    assert bot.edit_message_text.await_args.kwargs['chat_id'] == 1
    assert bot.edit_message_text.await_args.kwargs['message_id'] == 2
    assert bot.edit_message_text.await_args.kwargs['inline_message_id'] is None


async def test_caption_handle_edits_the_caption(bot: MagicMock):
    bot.edit_message_caption = AsyncMock(return_value=MagicMock(spec=Message))
    await MessageEditHandle(1, 2, as_caption=True).edit_text('hi')
    assert bot.edit_message_caption.await_args.kwargs['caption'] == 'hi'


async def test_inline_handle_edits_by_inline_message_id(bot: MagicMock):
    bot.edit_message_text = AsyncMock(return_value=True)
    assert await InlineMessageEditHandle('abc').edit_text('hi') is True
    kwargs = bot.edit_message_text.await_args.kwargs
    assert (kwargs['chat_id'], kwargs['message_id'], kwargs['inline_message_id']) == (
        None,
        None,
        'abc',
    )


async def test_not_modified_yields_false_only_when_allowed(bot: MagicMock):
    bot.edit_message_text = AsyncMock(side_effect=BadRequest('Message is not modified'))
    handle = MessageEditHandle(1, 2)
    assert await handle.edit('hi', allow_not_modified=True) is False
    with pytest.raises(BadRequest):
        await handle.edit('hi')


async def test_edit_without_content_is_refused(bot: MagicMock):
    with pytest.raises(TypeError):
        await InlineMessageEditHandle('abc').edit()


def test_a_handle_returns_the_message_that_it_sent():
    sent = MagicMock(spec=Message, text='hi')
    assert MessageEditHandle.from_message(sent).get_message() is sent
    assert InlineMessageEditHandle('abc').get_message() is None


@pytest.mark.parametrize(
    ('form', 'fields'),
    [('<iiiq', (5, 7, 42, -9)), ('<iqiq', (5, -1234567890, 7, -9))],
)
def test_a_handle_gives_the_id_of_its_message_in_the_chat(form: str, fields: tuple[int, ...]):
    id = urlsafe_b64encode(struct.pack(form, *fields)).decode().rstrip('=')
    assert InlineMessageEditHandle(id).get_message_id() == 7
    assert MessageEditHandle(1, 2).get_message_id() == 2


def test_an_inline_message_id_of_another_length_gives_no_message_id(
    caplog: pytest.LogCaptureFixture,
):
    assert InlineMessageEditHandle('abcd').get_message_id() is None
    assert 'inline_message_id of 3 bytes' in caplog.text


def test_a_private_chat_takes_edits_faster_than_a_group_or_an_inline_message():
    private, group = MessageEditHandle(5, 2).edit_secs(), MessageEditHandle(-5, 2).edit_secs()
    assert private < group == InlineMessageEditHandle('abc').edit_secs()
