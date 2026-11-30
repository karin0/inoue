import asyncio
import threading

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from yt_dlp.utils import DownloadCancelled

from bot import AudioPayload, inline_responder
from bot.inline_responder import InlineResponder
from inoue import ytdlp
from inoue.ytdlp import MAX_FILE_SIZE, get_ytdlp

from .fakes import FakeResponder

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _format(format_id: str, ext: str, size: int, *, video: bool, audio: bool) -> dict:
    return {
        'format_id': format_id,
        'ext': ext,
        'url': 'https://example.com/' + format_id,
        'filesize': size,
        'vcodec': 'avc1' if video else 'none',
        'acodec': 'mp4a' if audio else 'none',
        'height': 1080 if size > MAX_FILE_SIZE else 360,
    }


# `formats` is sorted from worst to best, as yt-dlp sorts them before selecting.
def _select(audio_only: bool, formats: list[dict]) -> list[str]:
    selector = get_ytdlp(audio_only).format_selector
    ctx = {'formats': formats, 'has_merged_format': False, 'incomplete_formats': False}
    return [f['format_id'] for f in selector(ctx)]


@pytest.fixture(autouse=True)
def fresh_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ytdlp, '_instances', [None, None])


def test_video_prefers_streams_that_fit():
    formats = [
        _format('small', 'mp4', MAX_FILE_SIZE // 4, video=True, audio=False),
        _format('big', 'mp4', MAX_FILE_SIZE * 2, video=True, audio=False),
        _format('a', 'm4a', MAX_FILE_SIZE // 8, video=False, audio=True),
    ]
    assert _select(False, formats) == ['small+a']


def test_video_fits_with_its_audio():
    formats = [
        _format('a_small', 'm4a', MAX_FILE_SIZE // 4, video=False, audio=True),
        _format('a_best', 'm4a', MAX_FILE_SIZE * 6 // 10, video=False, audio=True),
        _format('v', 'mp4', MAX_FILE_SIZE // 2, video=True, audio=False),
    ]
    assert _select(False, formats) == ['v+a_small']


def test_video_leaves_room_for_merging():
    formats = [
        _format('a_small', 'm4a', MAX_FILE_SIZE * 2 // 100, video=False, audio=True),
        _format('a_best', 'm4a', MAX_FILE_SIZE * 5 // 100, video=False, audio=True),
        _format('v', 'mp4', MAX_FILE_SIZE * 94 // 100, video=True, audio=False),
    ]
    assert _select(False, formats) == ['v+a_small']


def test_video_falls_back_to_an_oversized_stream():
    formats = [
        _format('big', 'mp4', MAX_FILE_SIZE * 2, video=True, audio=False),
        _format('a', 'm4a', MAX_FILE_SIZE // 8, video=False, audio=True),
    ]
    assert _select(False, formats) == ['big+a']


def test_audio_prefers_streams_that_fit():
    formats = [
        _format('a_big', 'm4a', MAX_FILE_SIZE * 2, video=False, audio=True),
        _format('a_small', 'webm', MAX_FILE_SIZE // 8, video=False, audio=True),
    ]
    assert _select(True, formats) == ['a_small']


@pytest.mark.parametrize(
    ('word', 'url'),
    [
        ('dQw4w9WgXcQ', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'),
        ('av12345', 'https://www.bilibili.com/video/av12345'),
        ('AV12345', 'https://www.bilibili.com/video/av12345'),
        ('BV1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        ('bv1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        ('information', None),
        ('PROGRAMMING', None),
        ('av1', None),
        ('av1234', None),
    ],
)
def test_a_bare_id_is_told_apart_from_a_word(word: str, url: str | None):
    assert ytdlp.restore_url(word) == url


def test_a_download_of_the_bot_ends_once_the_bot_stops(monkeypatch: pytest.MonkeyPatch):
    stops = []

    def extract(ydl, url: str, post: ytdlp.Report, stopped: Callable[[], bool]):
        stops.append(stopped)
        raise DownloadCancelled

    monkeypatch.setattr(ytdlp, 'extract', extract)
    with pytest.raises(DownloadCancelled):
        ytdlp.ytdlp_task('https://example.com/a', False, lambda _: None)

    (stopped,) = stops
    monkeypatch.setattr(ytdlp, 'app', SimpleNamespace(running=True))
    assert not stopped()
    monkeypatch.setattr(ytdlp, 'app', SimpleNamespace(running=False))
    assert stopped()


async def test_a_download_reports_whether_it_waits_and_posts_its_steps_on_the_loop(
    monkeypatch: pytest.MonkeyPatch,
):
    output = SimpleNamespace()
    started = threading.Event()

    def task(url: str, audio_only: bool, post: ytdlp.Report):
        post('Downloading')
        assert started.wait(5)
        return output

    monkeypatch.setattr(ytdlp, 'ytdlp_task', task)
    first: list[str] = []
    second: list[str] = []

    downloads = asyncio.gather(
        ytdlp.run_ytdlp('https://example.com/a', report=first.append),
        ytdlp.run_ytdlp('https://example.com/b', report=second.append),
    )
    await asyncio.sleep(0.01)
    assert (first, second) == (['Extracting', 'Downloading'], ['Queued'])
    started.set()
    results = await downloads

    assert results == [output, output]
    assert first == ['Extracting', 'Downloading']
    assert second == ['Queued', 'Downloading']


@pytest.fixture
def downloaded(monkeypatch: pytest.MonkeyPatch) -> AudioPayload:
    '''The media of every download, which reports one step and takes no time.'''
    media = AudioPayload(b'audio')
    output = MagicMock(size=3 << 20)
    output.payload.return_value = media

    async def run(url: str, *, audio_only: bool = False, report: ytdlp.Report | None = None):
        if report is not None:
            report('Extracting')
        await asyncio.sleep(0.01)
        return output

    monkeypatch.setattr(ytdlp, 'run_ytdlp', run)
    return media


async def test_a_download_shows_its_status_and_puts_the_media_in_its_place(
    downloaded: AudioPayload,
):
    rs = FakeResponder('/yta https://youtu.be/dQw4w9WgXcQ')
    rs.handle.secs = 60
    await ytdlp.handle_yta(rs)

    assert rs.output == ['Extracting']
    assert rs.handle.edits == [('Uploading 3.0 MB', None, None), (None, None, None)]
    assert rs.handle.media == [downloaded]


@pytest.mark.parametrize(
    'text', ['/yta https://youtu.be/dQw4w9WgXcQ s', '/yta s https://youtu.be/dQw4w9WgXcQ']
)
async def test_the_quiet_word_of_a_download_leaves_the_media_alone(
    downloaded: AudioPayload, text: str
):
    rs = FakeResponder(text)
    await ytdlp.handle_yta(rs)

    assert rs.output == [downloaded]
    assert rs.handle.edits == []


async def test_a_word_of_the_replied_message_does_not_quiet_a_download(downloaded: AudioPayload):
    rs = FakeResponder('/yta')
    rs.get_message().reply_to_message = MagicMock(text='s https://youtu.be/dQw4w9WgXcQ')
    await ytdlp.handle_yta(rs)

    assert rs.output == ['Extracting']


async def test_a_captured_download_shows_no_status(downloaded: AudioPayload):
    rs = FakeResponder('/yta https://youtu.be/dQw4w9WgXcQ')
    with rs.capture() as buf:
        await ytdlp.handle_yta(rs)

    assert buf == []
    assert rs.handle.edits == []


async def test_a_failed_download_puts_the_error_in_place_of_the_status(
    monkeypatch: pytest.MonkeyPatch,
):
    async def run(url: str, *, audio_only: bool = False, report: ytdlp.Report):
        report('Extracting')
        await asyncio.sleep(0.01)
        raise ValueError('No file downloaded')

    monkeypatch.setattr(ytdlp, 'run_ytdlp', run)
    rs = FakeResponder('/yt https://youtu.be/dQw4w9WgXcQ')
    await ytdlp.handle_yt(rs)

    assert rs.output == ['Extracting']
    assert rs.handle.edits == [('Download failed: ValueError: No file downloaded', None, None)]


async def test_a_guest_message_is_told_at_once_that_it_takes_no_video_note(
    monkeypatch: pytest.MonkeyPatch,
):
    answer = AsyncMock(return_value=MagicMock(inline_message_id='inline'))
    monkeypatch.setattr(inline_responder.bot, 'answer_guest_query', answer)
    monkeypatch.setattr(ytdlp, 'run_ytdlp', run := AsyncMock())
    msg = MagicMock(name='guest message', guest_query_id='guest')
    msg.text = '/ytn https://youtu.be/dQw4w9WgXcQ'

    await ytdlp.handle_ytn(InlineResponder(msg), msg)

    run.assert_not_called()
    assert answer.await_args is not None
    text = answer.await_args.args[1].input_message_content.message_text
    assert text == 'A video note cannot be sent in guest mode. Use /yt for the video.'
