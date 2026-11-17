from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from yt_dlp.utils import DownloadCancelled

from inoue import ytdlp
from inoue.ytdlp import MAX_FILE_SIZE, get_ytdlp

if TYPE_CHECKING:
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


def test_downloads_retry():
    params = get_ytdlp(False).params
    assert params.get('retries')
    assert params.get('fragment_retries')


def test_no_extractor_accepts_an_internal_host():
    # YoutubeDL lists the extractors it loaded only in `_ies`.
    ies = get_ytdlp(audio_only=False)._ies  # pyright: ignore[reportAttributeAccessIssue]
    reachable = set()
    for ie in ies.values():
        for case in getattr(ie, 'real_class', ie).get_testcases(include_onlymatching=True):
            if (u := urlsplit(case['url'])).scheme not in ('http', 'https'):
                continue
            for host in ('127.0.0.1:9428', '10.0.0.1'):
                if ie.suitable(urlunsplit(u._replace(netloc=host))):
                    reachable.add(ie.IE_NAME)
    assert reachable == set()


@pytest.mark.parametrize(
    ('word', 'url'),
    [
        ('dQw4w9WgXcQ', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'),
        ('av12345', 'https://www.bilibili.com/video/av12345'),
        ('BV1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        ('information', None),
        ('PROGRAMMING', None),
        ('av1', None),
        ('av1234', None),
    ],
)
def test_a_bare_id_is_told_apart_from_a_word(word: str, url: str | None):
    assert ytdlp.restore_url(word) == url


@pytest.mark.parametrize('audio_only', [False, True])
def test_download_ends_at_the_next_block_or_retry_once_the_bot_stops(
    monkeypatch: pytest.MonkeyPatch, audio_only: bool
):
    ydl = get_ytdlp(audio_only)
    (hook,) = ydl._progress_hooks  # pyright: ignore[reportAttributeAccessIssue]

    monkeypatch.setattr(ytdlp, 'app', SimpleNamespace(running=True))
    hook({'status': 'downloading'})
    assert ytdlp._backoff(0) == 1

    monkeypatch.setattr(ytdlp, 'app', SimpleNamespace(running=False))
    with pytest.raises(DownloadCancelled):
        hook({'status': 'downloading'})
    with pytest.raises(DownloadCancelled):
        ytdlp._backoff(0)


def _hosted(urls: list[str]) -> list[str]:
    # The stubs of yt-dlp require every field of a video here.
    info: Any = {'formats': [{'url': url} for url in urls]}
    get_ytdlp(False).pre_process(info)
    return [f['url'] for f in info['formats']]


def test_bilibili_streams_come_from_the_configured_host(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ytdlp, 'BILIBILI_HOST', 'upos-sz-mirror.example.com')
    urls = [
        'https://upos-hz-mirrorakam.akamaized.net/upgcxcode/1/2.m4s?os=akam&hdnts=x',
        'https://upos-sz-mirrorcosov.bilivideo.com/upgcxcode/1/3.m4s?os=cosovbv',
        'https://xy1x2x3x4xy.mcdn.bilivideo.cn:8082/v1/resource/4.m4s?os=mcdn',
        'https://rr1.googlevideo.com/videoplayback?id=5',
    ]
    assert _hosted(urls) == [
        'https://upos-sz-mirror.example.com/upgcxcode/1/2.m4s?os=akam&hdnts=x',
        'https://upos-sz-mirror.example.com/upgcxcode/1/3.m4s?os=cosovbv',
        *urls[2:],
    ]


def test_streams_keep_their_hosts_without_a_configured_one(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ytdlp, 'BILIBILI_HOST', None)
    urls = ['https://upos-hz-mirrorakam.akamaized.net/upgcxcode/1/2.m4s']
    assert _hosted(urls) == urls
