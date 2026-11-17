import asyncio

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram.error import TimedOut

from bot import AudioPayload, Progress, VoicePayload, inline_responder
from bot.inline_responder import InlineResponder

from .fakes import FakeEditHandle, FakeResponder, settle

if TYPE_CHECKING:
    from pathlib import Path


async def test_the_first_status_is_a_reply_and_each_later_one_an_edit():
    rs = FakeResponder()
    progress = Progress(rs)
    progress.set('Queued')
    await asyncio.sleep(0.01)
    progress.set('Downloading')
    await asyncio.sleep(0.01)
    await progress.close()

    assert rs.output == ['Queued']
    assert [text for text, *_ in rs.handle.edits] == ['Downloading']


async def test_the_statuses_set_during_the_pause_between_edits_show_as_the_latest_one():
    rs = FakeResponder()
    rs.handle.secs = 0.05
    progress = Progress(rs)
    progress.set('1%')
    await asyncio.sleep(0.01)
    for percent in (2, 3, 4):
        progress.set(f'{percent}%')
    await asyncio.sleep(0.1)
    await progress.close()

    assert rs.output == ['1%']
    assert [text for text, *_ in rs.handle.edits] == ['4%']


async def test_closing_leaves_the_latest_status_without_waiting_for_the_pause():
    rs = FakeResponder()
    rs.handle.secs = 60
    progress = Progress(rs)
    progress.set('Encoding', 'MarkdownV2')
    await asyncio.sleep(0.01)
    progress.set('Encoded')
    await progress.close()

    assert rs.replies == [('Encoding', 'MarkdownV2', None)]
    assert rs.handle.edits == [('Encoded', None, None)]


async def test_a_media_that_an_edit_carries_takes_the_place_of_the_status():
    rs = FakeResponder()
    rs.handle.secs = 60
    progress = Progress(rs)
    progress.set('Downloading')
    await asyncio.sleep(0.01)
    progress.set('Uploading')
    await progress.replace(media=(audio := AudioPayload(b'audio')))

    assert rs.output == ['Downloading']
    assert rs.handle.edits == [('Uploading', None, None), (None, None, None)]
    assert rs.handle.media == [audio]
    assert not rs.handle.deleted


async def test_a_media_that_no_edit_carries_is_a_reply_and_the_status_is_removed():
    rs = FakeResponder()
    progress = Progress(rs)
    progress.set('Encoding')
    await asyncio.sleep(0.01)
    await progress.replace(media=(voice := VoicePayload(b'voice')))

    assert rs.output == ['Encoding', voice]
    assert rs.handle.deleted


async def test_an_error_takes_the_place_of_the_status():
    rs = FakeResponder()
    progress = Progress(rs)
    progress.set('Downloading')
    await asyncio.sleep(0.01)
    await progress.replace('Download failed')

    assert rs.output == ['Downloading']
    assert rs.handle.edits == [('Download failed', None, None)]


async def test_a_quiet_progress_replies_with_the_result_alone():
    rs = FakeResponder()
    progress = Progress(rs, quiet=True)
    progress.set('Downloading')
    await settle()
    await progress.replace(media=(audio := AudioPayload(b'audio')))

    assert rs.output == [audio]
    assert rs.handle.edits == []


async def test_a_deleted_progress_removes_its_status():
    rs = FakeResponder()
    progress = Progress(rs)
    progress.set('Encoding')
    await asyncio.sleep(0.01)
    await progress.delete()
    progress.set('Late')
    await settle()

    assert rs.output == ['Encoding']
    assert rs.handle.deleted
    assert rs.handle.edits == []


async def test_a_status_that_telegram_fails_to_take_leaves_the_next_one_to_show(
    monkeypatch: pytest.MonkeyPatch,
):
    rs = FakeResponder()
    progress = Progress(rs)
    progress.set('Queued')
    await asyncio.sleep(0.01)
    monkeypatch.setattr(FakeEditHandle, 'edit_text', AsyncMock(side_effect=TimedOut()))
    progress.set('1%')
    await asyncio.sleep(0.01)
    monkeypatch.undo()
    progress.set('2%')
    await asyncio.sleep(0.01)
    await progress.close()

    assert [text for text, *_ in rs.handle.edits] == ['2%']


async def test_a_guest_answer_with_the_status_becomes_the_media_without_a_caption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    answer = AsyncMock(return_value=MagicMock(inline_message_id='inline'))
    edit_text = AsyncMock(return_value=True)
    edit_media = AsyncMock(return_value=True)
    monkeypatch.setattr(inline_responder.bot, 'answer_guest_query', answer)
    monkeypatch.setattr(inline_responder.bot, 'edit_message_text', edit_text)
    monkeypatch.setattr(inline_responder.bot, 'edit_message_media', edit_media)
    staged = AudioPayload('file-id')
    monkeypatch.setattr(AudioPayload, 'stage', AsyncMock(return_value=staged))
    (file := tmp_path / 'a.m4a').write_bytes(b'audio')

    rs = InlineResponder(MagicMock(name='guest message', guest_query_id='guest'))
    progress = Progress(rs)
    progress.set('Extracting')
    await asyncio.sleep(0.01)
    progress.set('Uploading')
    await progress.replace(media=AudioPayload(file))

    assert answer.await_args is not None
    assert answer.await_args.args[1].input_message_content.message_text == 'Extracting'
    assert [call.args[0] for call in edit_text.await_args_list] == ['Uploading']
    (call,) = edit_media.await_args_list
    assert (call.args[0].media, call.args[0].caption) == ('file-id', None)
    assert call.kwargs['inline_message_id'] == 'inline'
