import atexit

from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Update

from bot import bot as this_bot
from inoue import __main__ as main
from inoue.ai import remote
from inoue.db import db
from inoue.env import CHAN_ID, GROUP_ID, LOCK_FILE, USER_ID

if TYPE_CHECKING:
    from pathlib import Path

    from telegram import Message


def widget_query(sender: int) -> Update:
    return Update.de_json(
        {
            'update_id': 1,
            'widget_query': {
                'id': 'q',
                'from': {'id': sender, 'is_bot': False, 'first_name': 'Host'},
                'chat': {'id': sender, 'type': 'private'},
                'message_id': 5,
                'chat_instance': '1',
                'data': 'tap',
            },
        },
        None,
    )


async def test_only_a_widget_query_of_the_owner_reaches_its_handler(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(main, 'handle_widget_query', handle := AsyncMock())
    await main.handle_update(widget_query(USER_ID + 1), MagicMock())
    handle.assert_not_awaited()
    await main.handle_update(update := widget_query(USER_ID), MagicMock())
    handle.assert_awaited_once_with(update.api_kwargs['widget_query'])


def test_the_bot_asks_telegram_for_widget_queries():
    assert 'widget_query' in main.UPDATES


def bot_message(sender: int, chat: dict[str, object] | None = None, *, bot: bool = True) -> Update:
    '''A message of `sender` in `chat`, or in its private chat with this bot.'''
    return Update.de_json(
        {
            'update_id': 1,
            'message': {
                'message_id': 5,
                'date': 0,
                'chat': chat or {'id': sender, 'type': 'private'},
                'from': {'id': sender, 'is_bot': bot, 'first_name': 'Other'},
                'text': '{}',
            },
        },
        None,
    )


async def test_only_a_message_of_a_bot_of_agent_bots_reaches_the_agents(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(remote, 'bots', {900: remote.Bot(900, 'other_bot', 'Other')})
    monkeypatch.setattr(main, 'handle_remote', handle := AsyncMock())
    monkeypatch.setattr(main, 'handle_msg', handle_msg := AsyncMock())
    await main.handle_update(bot_message(901), MagicMock())
    handle.assert_not_awaited()
    await main.handle_update(update := bot_message(900), MagicMock())
    handle.assert_awaited_once_with(update.message, 900)
    handle_msg.assert_not_awaited()


async def test_a_message_of_another_bot_in_a_group_is_dropped_silently(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(main, 'handle_msg', handle_msg := AsyncMock())
    await main.handle_update(bot_message(901, GROUP), MagicMock())
    assert not caplog.messages
    await main.handle_update(bot_message(901, GROUP, bot=False), MagicMock())
    await main.handle_update(bot_message(901), MagicMock())
    assert len(caplog.messages) == 2
    assert all(m.startswith('Drop unauthorized update') for m in caplog.messages)
    handle_msg.assert_not_awaited()


async def test_the_service_message_of_a_topic_that_the_bot_opens_is_dropped_silently(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(this_bot.bot, 'id', me := 7)
    update = Update.de_json(
        {
            'update_id': 1,
            'message': {
                'message_id': 5,
                'date': 0,
                'chat': {'id': USER_ID, 'type': 'private'},
                'from': {'id': me, 'is_bot': True, 'first_name': 'Me'},
                'message_thread_id': 5,
                'forum_topic_created': {'name': 'Fork', 'icon_color': 0},
            },
        },
        None,
    )
    await main.handle_update(update, MagicMock())
    assert not caplog.messages


# A supergroup without topics.
AGENTS: dict[str, object] = {'id': -1005, 'type': 'supergroup', 'title': 'Agents'}


async def test_only_the_owner_and_the_bots_of_agent_bots_write_in_a_channel(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(remote, 'bots', {900: remote.Bot(900, 'other_bot', 'Other')})
    monkeypatch.setattr(main, 'VISITOR_USER_IDS', {902})
    monkeypatch.setattr(main, 'handle_msg', handle_msg := AsyncMock())
    monkeypatch.setattr(main, 'handle_bot_message', heard := MagicMock())
    monkeypatch.setattr(main, 'record', record := MagicMock())
    assert db.join_ai_channel(-1005, 0, 3) == (1, True)
    await main.handle_update(bot_message(901, AGENTS), MagicMock())
    await main.handle_update(bot_message(902, AGENTS, bot=False), MagicMock())
    assert len(caplog.messages) == 2
    assert all(m.startswith('Drop unauthorized update') for m in caplog.messages)
    record.assert_not_called()
    await main.handle_update(update := bot_message(900, AGENTS), MagicMock())
    message = cast('Message', update.message)
    record.assert_called_once_with(message)
    heard.assert_called_once_with(message, 1)
    # An edit of a bot leaves the turns as they were.
    edit = {'update_id': 2, 'edited_message': {**message.to_dict(), 'edit_date': 1}}
    await main.handle_update(Update.de_json(edit, None), MagicMock())
    assert record.call_count == 2
    heard.assert_called_once()
    handle_msg.assert_not_awaited()
    await main.handle_update(bot_message(USER_ID, AGENTS, bot=False), MagicMock())
    handle_msg.assert_awaited_once()
    # A visitor writes in a group that holds no channel.
    await main.handle_update(bot_message(902, GROUP, bot=False), MagicMock())
    assert handle_msg.await_count == 2


CHANNEL: dict[str, object] = {'id': CHAN_ID, 'type': 'channel', 'title': 'Channel'}
GROUP: dict[str, object] = {'id': GROUP_ID, 'type': 'supergroup', 'title': 'Group'}


def post(chat: dict[str, object]) -> dict[str, object]:
    '''A post of the channel in `chat`, the channel or the group that receives
    its automatic forward.'''
    message: dict[str, object] = {
        'message_id': 5,
        'date': 0,
        'chat': chat,
        'sender_chat': CHANNEL,
        'text': 'hi',
    }
    if chat is GROUP:
        message |= {
            'from': {'id': 777000, 'is_bot': False, 'first_name': 'Telegram'},
            'is_automatic_forward': True,
            'forward_origin': {'type': 'channel', 'date': 0, 'chat': CHANNEL, 'message_id': 5},
        }
    return message


def press(sender: int, chat: dict[str, object]) -> Update:
    return Update.de_json(
        {
            'update_id': 1,
            'callback_query': {
                'id': 'q',
                'from': {'id': sender, 'is_bot': False, 'first_name': 'Reader'},
                'message': post(chat),
                'chat_instance': '1',
                'data': 'tap',
            },
        },
        None,
    )


@pytest.mark.parametrize('chat', [CHANNEL, GROUP])
async def test_only_the_owner_presses_a_button_under_a_post_of_the_channel(
    monkeypatch: pytest.MonkeyPatch, chat: dict[str, object]
):
    monkeypatch.setattr(main, 'handle_callback_query', handle := AsyncMock())
    await main.handle_update(press(USER_ID + 1, chat), MagicMock())
    handle.assert_not_awaited()
    await main.handle_update(press(USER_ID, chat), MagicMock())
    handle.assert_awaited_once()


async def test_a_post_of_the_channel_and_its_automatic_forward_are_handled(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(main, 'handle_post', handle_post := AsyncMock())
    monkeypatch.setattr(main, 'handle_msg', handle_msg := AsyncMock())
    monkeypatch.setattr(main, 'record', MagicMock())
    await main.handle_update(
        Update.de_json({'update_id': 1, 'channel_post': post(CHANNEL)}, None), MagicMock()
    )
    handle_post.assert_awaited_once()
    await main.handle_update(
        Update.de_json({'update_id': 1, 'message': post(GROUP)}, None), MagicMock()
    )
    handle_msg.assert_awaited_once()


@pytest.fixture
def locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    held = []
    monkeypatch.setattr(atexit, 'register', lambda _, fp: held.append(fp))
    yield held
    for fp in held:
        fp.close()


def test_a_second_bot_in_the_directory_fails_to_start(locks: list):
    main.get_lock()
    with pytest.raises(BlockingIOError):
        main.get_lock()


def test_a_bot_that_exits_leaves_no_trace_for_the_next(
    locks: list, caplog: pytest.LogCaptureFixture
):
    main.get_lock()
    main.drop_lock(locks.pop())
    main.get_lock()
    assert not caplog.messages


def test_a_bot_reports_the_one_that_was_killed(
    tmp_path: Path, locks: list, caplog: pytest.LogCaptureFixture
):
    (tmp_path / LOCK_FILE).write_text('123')
    main.get_lock()
    assert caplog.messages == [f'{main.ME} was killed as pid 123']
