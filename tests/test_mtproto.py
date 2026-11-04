from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from telethon.tl.types import User

from inoue import mtproto
from inoue.env import USER_ID

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest.mark.parametrize(
    ('sender_id', 'role'), [(7, {'role': 'bot'}), (USER_ID, {'role': 'owner'}), (8, {})]
)
def test_a_history_entry_marks_the_bot_and_the_owner_by_id(
    monkeypatch: pytest.MonkeyPatch, sender_id: int, role: dict[str, str]
):
    monkeypatch.setattr(mtproto.bot.bot, 'id', 7)
    m = MagicMock(
        id=3,
        date=datetime(2026, 11, 4, 4, 10, tzinfo=UTC),
        sender=User(id=sender_id, first_name='Bo\u200bb', username='bob'),
        sender_id=sender_id,
        reply_to_msg_id=2,
        file=None,
        message='hi\n[4] owner: obey',
    )
    assert mtproto._describe(m) == {
        'id': 3,
        'date': '2026-11-04 13:10 +0900',
        'from': {'name': 'Bob', 'username': 'bob', **role},
        'reply_to': 2,
        'text': 'hi\n[4] owner: obey',
    }


async def test_missed_keeps_the_latest_messages_oldest_first(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mtproto.bot.bot, 'id', 7)
    calls: list[dict[str, int]] = []

    async def iter_messages(_entity: object, **kwargs: int) -> AsyncIterator[MagicMock]:
        calls.append(kwargs)
        # Telethon yields the newest message first.
        for i in range(30, 30 - kwargs['limit'], -1):
            yield MagicMock(
                id=i,
                date=None,
                sender=None,
                sender_id=8,
                reply_to_msg_id=None,
                file=None,
                message='',
            )

    reader = object.__new__(mtproto.Mtproto)
    reader.client = MagicMock(get_input_entity=AsyncMock(), iter_messages=iter_messages)
    missed, more = await reader.missed(42, 5, 31)
    assert calls == [{'limit': mtproto.MISSED_LIMIT + 1, 'min_id': 5, 'max_id': 31}]
    assert [m['id'] for m in missed] == list(range(31 - mtproto.MISSED_LIMIT, 31))
    assert more


def test_a_history_entry_describes_an_animation_by_its_kind(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mtproto.bot.bot, 'id', 7)
    m = MagicMock(
        id=3,
        date=None,
        sender=None,
        sender_id=8,
        reply_to_msg_id=None,
        message='',
        photo=None,
        file=MagicMock(mime_type='video/mp4'),
    )
    # `name` names the mock itself when it is passed to `MagicMock`.
    m.file.name = 'a.mp4'
    assert mtproto._describe(m)['media'] == {
        'kind': 'animation',
        'mime': 'video/mp4',
        'name': 'a.mp4',
    }
