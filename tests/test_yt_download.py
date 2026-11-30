import os
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from yt_dlp.utils import DownloadCancelled

from inoue import yt_download
from inoue.yt_download import Steps, create_ytdlp, extract

_WITHOUT_BOT = {k: v for k, v in os.environ.items() if k != 'TELEGRAM_BOT_TOKEN'}


def test_the_downloads_import_nothing_of_the_bot():
    code = "import sys, inoue.yt_download; assert not {'bot', 'telegram'} & set(sys.modules)"
    subprocess.run(  # noqa: S603 -- runs this interpreter on a fixed script
        [sys.executable, '-c', code], env=_WITHOUT_BOT, check=True, timeout=60
    )


def test_the_command_tells_its_usage_from_another_directory_without_the_bot(tmp_path: Path):
    env = _WITHOUT_BOT | {'PYTHONPATH': str(Path(__file__).parents[1])}
    run = subprocess.run(
        [sys.executable, '-m', 'inoue.yt_download', '--help'],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith('usage: python -m inoue.yt_download [-h] text [text ...]\n')


@pytest.mark.parametrize(
    ('args', 'url'),
    [
        (['BV1GJ411x7h7'], 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        (
            ['see', 'www.bilibili.com/video/BV1GJ411x7h7?spm_id_from=333.1007'],
            'https://www.bilibili.com/video/BV1GJ411x7h7',
        ),
    ],
)
def test_the_command_downloads_the_link_that_yt_finds(
    monkeypatch: pytest.MonkeyPatch, args: list[str], url: str
):
    downloads: list[str] = []
    monkeypatch.setattr(
        yt_download, 'create_ytdlp', lambda _: SimpleNamespace(download=downloads.extend)
    )
    monkeypatch.setattr(sys, 'argv', ['yt_download', *args])
    yt_download.main()
    assert downloads == [url]


def test_the_command_refuses_a_text_without_a_link(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(yt_download, 'create_ytdlp', lambda _: pytest.fail('downloaded'))
    monkeypatch.setattr(sys, 'argv', ['yt_download', 'nothing', 'here'])
    with pytest.raises(SystemExit) as exited:
        yt_download.main()
    assert exited.value.code == 2


def test_the_options_of_a_caller_override_the_shared_ones():
    params = create_ytdlp({'quiet': False, 'outtmpl': 'x.%(ext)s'}).params
    assert params.get('quiet') is False
    assert params.get('retries')
    assert params.get('fragment_retries')


def test_no_extractor_accepts_an_internal_host():
    # YoutubeDL lists the extractors it loaded only in `_ies`.
    ies = create_ytdlp({})._ies  # pyright: ignore[reportAttributeAccessIssue]
    reachable = set()
    for ie in ies.values():
        for case in getattr(ie, 'real_class', ie).get_testcases(include_onlymatching=True):
            if (u := urlsplit(case['url'])).scheme not in ('http', 'https'):
                continue
            for host in ('127.0.0.1:9428', '10.0.0.1'):
                if ie.suitable(urlunsplit(u._replace(netloc=host))):
                    reachable.add(ie.IE_NAME)
    assert reachable == set()


def test_a_download_ends_at_the_next_block_or_retry_once_stopped(monkeypatch: pytest.MonkeyPatch):
    ydl = create_ytdlp({})
    (hook,) = ydl._progress_hooks  # pyright: ignore[reportAttributeAccessIssue]
    # The stubs of yt-dlp lack the 'http' key of 'retry_sleep_functions'.
    params: Any = ydl.params
    backoff = params['retry_sleep_functions']['http']
    outcomes: list[str] = []

    def extract_info(url: str):
        for call in (lambda: backoff(0), lambda: hook({'status': 'downloading'})):
            try:
                call()
                outcomes.append('went on')
            except DownloadCancelled:
                outcomes.append('ended')
        return {'id': url}

    monkeypatch.setattr(ydl, 'extract_info', extract_info)
    stopped = False
    assert extract(ydl, 'a', lambda _: None, lambda: stopped) == {'id': 'a'}
    stopped = True
    extract(ydl, 'b', lambda _: None, lambda: stopped)
    assert outcomes == ['went on', 'went on', 'ended', 'ended']


def _hosted(urls: list[str]) -> list[str]:
    # The stubs of yt-dlp require every field of a video here.
    info: Any = {'formats': [{'url': url} for url in urls]}
    create_ytdlp({}).pre_process(info)
    return [f['url'] for f in info['formats']]


def test_bilibili_streams_come_from_the_configured_host(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(yt_download, 'BILIBILI_HOST', 'upos-sz-mirror.example.com')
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
    monkeypatch.setattr(yt_download, 'BILIBILI_HOST', None)
    urls = ['https://upos-hz-mirrorakam.akamaized.net/upgcxcode/1/2.m4s']
    assert _hosted(urls) == urls


def _steps() -> tuple[Steps, list[str]]:
    posted: list[str] = []
    return Steps(posted.append), posted


def test_the_steps_of_a_download_are_posted_with_the_progress_of_each_stream(
    monkeypatch: pytest.MonkeyPatch,
):
    now = 0
    monkeypatch.setattr(yt_download.time, 'monotonic', lambda: now)
    steps, posted = _steps()

    steps.extracting()
    steps.downloading(
        {'status': 'downloading', 'downloaded_bytes': 27 << 20, 'total_bytes': 66 << 20}
    )
    steps.downloading({'status': 'finished'})
    steps.downloading(
        {
            'status': 'downloading',
            'downloaded_bytes': 1 << 20,
            'total_bytes_estimate': 4 << 20,
            'speed': 3.2 * (1 << 20),
        }
    )
    steps.downloading({'status': 'finished'})
    steps.postprocessing({'status': 'started', 'postprocessor': 'Rehost'})
    steps.postprocessing({'status': 'started', 'postprocessor': 'Merger'})
    steps.postprocessing({'status': 'finished', 'postprocessor': 'Merger'})

    assert posted == [
        'Extracting',
        'Downloading stream 1: 40% of 66.0 MB',
        'Downloading stream 2: 25% of 4.0 MB at 3.2 MB/s',
        'Merging',
    ]


def test_the_progress_of_a_stream_is_posted_once_a_second(monkeypatch: pytest.MonkeyPatch):
    now = 0
    monkeypatch.setattr(yt_download.time, 'monotonic', lambda: now)
    steps, posted = _steps()

    for at, size in ((0, 1), (0.5, 2), (1, 3)):
        now = at
        steps.downloading({'status': 'downloading', 'downloaded_bytes': size << 20})

    assert posted == ['Downloading stream 1: 1.0 MB', 'Downloading stream 1: 3.0 MB']
