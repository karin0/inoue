import asyncio

from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import Message
from telegram.error import BadRequest

from bot import RICH_BYTES
from inoue import gather, md
from inoue.ctx import use_context
from inoue.env import MEDIA_STAGING_CHAT_ID, MEDIA_STAGING_MESSAGE_THREAD_ID
from inoue.handlers import handle_msg
from inoue.md import handle_md

from .fakes import HOST, FakeResponder


@pytest.fixture(autouse=True)
def _host():
    with use_context(MagicMock(name='update'), None, HOST):
        yield


@pytest.fixture
def staging(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    staged = MagicMock(spec=Message, api_kwargs={'rich_message': {'blocks': ['parsed']}})
    send = AsyncMock(return_value=staged)
    monkeypatch.setattr(md, 'send_rich', send)
    return send


class _Refusing(FakeResponder):
    async def reply_rich(self, text: str, *, html: bool = False, quote=None):
        raise BadRequest("Can't parse entities")


async def _md(text: str, rs_type: type[FakeResponder] = FakeResponder) -> FakeResponder:
    rs = rs_type(text)
    await handle_md(rs, rs.get_arg())
    return rs


async def test_md_sends_a_short_text_at_once(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gather, 'GATHER_SECS', 60)
    rs = await asyncio.wait_for(_md('/md **bold**\n\n- item'), 1)
    assert rs.rich == ['**bold**\n\n- item']
    assert rs.replies == []

    rs = await _md('/md')
    assert rs.replies[0][0] == 'Usage: /md <markdown>'

    rs = FakeResponder('/md x')
    rs.rich = None
    await handle_md(rs, rs.get_arg())
    assert rs.replies[0][0] == 'This reply cannot be a rich message.'

    rs = await _md('/md x', _Refusing)
    assert rs.replies[0][0] == "Telegram refused the markdown: Can't parse entities"


async def test_md_refuses_markdown_longer_than_a_rich_message_holds(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(gather, 'GATHER_SECS', 0)
    rs = await _md('/md ' + '字' * (RICH_BYTES // 3 + 1))
    assert rs.rich == rs.blocks == []
    assert rs.replies[0][0] == (
        f'The markdown takes {RICH_BYTES + 3 - RICH_BYTES % 3} bytes, '
        f'and a rich message holds {RICH_BYTES}.'
    )


async def test_md_joins_the_parts_that_a_client_cut_a_long_text_into(
    monkeypatch: pytest.MonkeyPatch, staging: AsyncMock
):
    monkeypatch.setattr(gather, 'GATHER_SECS', 0.05)
    first = 'a' * md.CUT_LENGTH
    command = FakeResponder(f'/md {first}', message_id=1000)
    third = FakeResponder('third\n' * md.SCREEN_LINES, message_id=1002)
    # A part that reads as a command still belongs to the text.
    second = FakeResponder('/sort 2 1', message_id=1001)
    edit = FakeResponder('second edited', message_id=1001)
    edit.get_message().edit_date = MagicMock(name='edit_date')

    async def edited():
        # An edit of a part during the wait leaves the text as it was.
        assert md.take(edit, edit.get_message()) is None

    await asyncio.gather(
        handle_md(command, command.get_arg()), handle_msg(third), handle_msg(second), edited()
    )
    assert (
        staging.await_args_list[0].args[1]
        == f'{first}\n\n/sort 2 1\n\n' + 'third\n' * md.SCREEN_LINES
    )
    assert len(command.blocks or ()) == 1
    assert second.replies == third.replies == second.rich == third.rich == []

    # A text after the parts have arrived goes on to the other handlers.
    later = FakeResponder('later')
    assert md.take(later, later.get_message()) is None


async def test_md_folds_a_text_longer_than_a_screen_into_a_quotation(staging: AsyncMock):
    rows = ['line'] * md.SCREEN_LINES
    rs = await _md('/md ' + '\n'.join(rows))
    assert rs.rich == ['\n'.join(rows)]
    staging.assert_not_called()

    # A line of wide characters takes two columns each.
    long = '\n'.join([*rows, '字' * (md.SCREEN_COLUMNS // 2)])
    rs = await _md(f'/md {long}')
    assert rs.rich == []
    assert rs.blocks == [[{'type': 'expandable_blockquote', 'blocks': ['parsed']}]]
    staging.assert_awaited_once_with(
        MEDIA_STAGING_CHAT_ID,
        long,
        message_thread_id=MEDIA_STAGING_MESSAGE_THREAD_ID,
        reply_to=None,
        disable_notification=True,
    )

    # A reply that takes no blocks shows the text whole.
    rs = FakeResponder(f'/md {long}')
    rs.blocks = None
    await handle_md(rs, rs.get_arg())
    assert rs.rich == [long]
