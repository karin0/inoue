from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Message

from bot import PhotoPayload, payload
from bot.message_responder import MessageResponder


def message() -> MagicMock:
    m = MagicMock(spec=Message, chat_id=1, message_id=10, is_topic_message=False)
    m.direct_messages_topic = None
    m.reply_text = AsyncMock(return_value=MagicMock(spec=Message, chat_id=1, message_id=11))
    return m


@pytest.mark.parametrize(('quote', 'quoted'), [(None, 10), (7, 7)])
async def test_a_text_reply_quotes_the_wrapped_message_or_the_one_given(
    quote: int | None, quoted: int
):
    m = message()
    await MessageResponder(m).reply('hi', quote=quote)
    assert m.reply_text.call_args.kwargs['reply_to_message_id'] == quoted


@pytest.mark.parametrize(('quote', 'quoted'), [(None, 10), (7, 7)])
async def test_a_media_reply_quotes_the_wrapped_message_or_the_one_given(
    monkeypatch: pytest.MonkeyPatch, quote: int | None, quoted: int
):
    send = AsyncMock(return_value=MagicMock(spec=Message, chat_id=1, message_id=11, caption=None))
    monkeypatch.setattr(payload.bot, 'send_photo', send)
    await MessageResponder(message()).reply(media=PhotoPayload(b'x'), quote=quote)
    assert send.call_args.kwargs['reply_parameters'].message_id == quoted
