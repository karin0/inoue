from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Update

from inoue import __main__ as main
from inoue.env import USER_ID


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
