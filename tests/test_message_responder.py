from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Message, ReplyParameters
from telegram.constants import ChatType
from telegram.error import BadRequest

from bot import PhotoPayload, message_responder, payload, rich, widget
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


@pytest.mark.parametrize(('topic', 'thread'), [(False, None), (True, 4)])
async def test_a_dice_reply_quotes_the_wrapped_message_in_its_topic(
    monkeypatch: pytest.MonkeyPatch, topic: bool, thread: int | None
):
    m = message()
    m.is_topic_message = topic
    m.message_thread_id = 4
    sent = MagicMock(spec=Message, chat_id=1, message_id=11)
    monkeypatch.setattr(message_responder.bot, 'send_dice', send := AsyncMock(return_value=sent))
    rs = MessageResponder(m)
    assert rs.takes_dice()
    assert (await rs.reply_dice('🎲')).get_message() is sent
    send.assert_awaited_once_with(
        1,
        emoji='🎲',
        message_thread_id=thread,
        reply_parameters=ReplyParameters(10, allow_sending_without_reply=True),
    )


@pytest.mark.parametrize(('topic', 'thread'), [(True, 4), (False, None)])
async def test_a_rich_reply_quotes_the_wrapped_message_in_its_topic(
    monkeypatch: pytest.MonkeyPatch, topic: bool, thread: int | None
):
    m = message()
    m.is_topic_message = topic
    m.message_thread_id = 4
    sent = MagicMock(spec=Message, chat_id=1, message_id=11)
    request = AsyncMock(return_value=sent)
    monkeypatch.setattr(rich.bot, 'do_api_request', request)
    handle = await MessageResponder(m).reply_rich('# a')
    assert handle.get_message() is sent
    request.assert_awaited_once_with(
        'sendRichMessage',
        {
            'chat_id': 1,
            'message_thread_id': thread,
            'disable_notification': None,
            'rich_message': {'markdown': '# a'},
            'reply_parameters': ReplyParameters(10, allow_sending_without_reply=True),
        },
        Message,
    )


@pytest.mark.parametrize(('topic', 'thread'), [(False, None), (True, 4)])
async def test_a_widget_reply_quotes_the_wrapped_message_in_its_topic(
    monkeypatch: pytest.MonkeyPatch, topic: bool, thread: int | None
):
    m = message()
    m.is_topic_message = topic
    m.message_thread_id = 4
    sent = MagicMock(spec=Message, chat_id=1, message_id=11)
    request = AsyncMock(return_value=sent)
    monkeypatch.setattr(widget.bot, 'do_api_request', request)
    handle = await MessageResponder(m).reply_widget('<p>a</p>', '{}', 'c', allow_queries=True)
    assert handle.get_message() is sent
    request.assert_awaited_once_with(
        'sendWidget',
        {
            'chat_id': 1,
            'message_thread_id': thread,
            'html': '<p>a</p>',
            'chat_data': '{}',
            'caption': 'c',
            'allow_queries': True,
            'reply_parameters': ReplyParameters(10, allow_sending_without_reply=True),
        },
        Message,
    )


def test_only_an_uncaptured_reply_in_a_private_chat_takes_a_widget():
    m = message()
    m.chat.type = ChatType.PRIVATE
    rs = MessageResponder(m)
    assert rs.takes_widget()
    with rs.capture():
        assert not rs.takes_widget()
    m.chat.type = ChatType.SUPERGROUP
    assert not rs.takes_widget()


async def test_a_rich_reply_takes_blocks(monkeypatch: pytest.MonkeyPatch):
    sent = MagicMock(spec=Message, chat_id=1, message_id=11)
    request = AsyncMock(return_value=sent)
    monkeypatch.setattr(rich.bot, 'do_api_request', request)
    rs = MessageResponder(message())
    assert rs.takes_rich_blocks()
    handle = await rs.reply_rich_blocks([{'type': 'paragraph', 'text': 'a'}])
    assert handle.get_message() is sent
    [call] = request.await_args_list
    assert call.args[1]['rich_message'] == {'blocks': [{'type': 'paragraph', 'text': 'a'}]}


async def test_a_rich_reply_and_its_edit_take_html(monkeypatch: pytest.MonkeyPatch):
    sent = MagicMock(spec=Message, chat_id=1, message_id=11)
    request = AsyncMock(return_value=sent)
    monkeypatch.setattr(rich.bot, 'do_api_request', request)
    handle = await MessageResponder(message()).reply_rich('<p>a</p>', html=True)
    [call] = request.await_args_list
    assert call.args[1]['rich_message'] == {'html': '<p>a</p>'}
    assert handle.takes_rich()
    await handle.edit_rich('<p>b</p>', html=True)
    request.assert_awaited_with(
        'editMessageText',
        {
            'chat_id': 1,
            'message_id': 11,
            'inline_message_id': None,
            'rich_message': {'html': '<p>b</p>'},
            'reply_markup': None,
        },
    )
    # A refresh may change nothing.
    request.side_effect = BadRequest('Message is not modified')
    await handle.edit_rich('<p>b</p>', html=True)
    request.side_effect = BadRequest('Message to edit not found')
    with pytest.raises(BadRequest):
        await handle.edit_rich('<p>c</p>', html=True)
