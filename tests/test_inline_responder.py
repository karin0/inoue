from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Chat, Message, MessageEntity, PhotoSize

from bot import env, inline_responder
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
