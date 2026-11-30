'''Downloads with yt-dlp under the settings that the bot and the command line
share. A process runs one download at a time, since the hooks of yt-dlp reach
the running download through this module.'''

import logging
import math
import os
import re
import time

from typing import TYPE_CHECKING, Any, cast

from .links import extract_url

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from yt_dlp import YoutubeDL
    from yt_dlp.postprocessor.common import PostProcessor

type Report = Callable[[str], None]

log = logging.getLogger(__name__)

COOKIE_FILE = os.environ.get('YT_DLP_COOKIE_FILE')

# Bilibili assigns each stream to one of its hosts, some of which can be slow from
# a given network, and every such host accepts the URL signed for another.
BILIBILI_HOST = os.environ.get('BILIBILI_CDN_HOST')
BILIBILI_HOSTS = re.compile(r'upos-[\w-]+\.(?:bilivideo\.com|akamaized\.net)')

POSTPROCESSING = {'Merger': 'Merging', 'ExtractAudio': 'Converting', 'VideoConvertor': 'Converting'}


def megabytes(size: float) -> str:
    return f'{size / (1 << 20):.1f} MB'


class Steps:
    '''Posts the step that one download is at, and the progress of a stream at
    most once a second.'''

    __slots__ = ('_post', '_streams', '_posted')

    def __init__(self, post: Report):
        self._post = post
        self._streams = 0
        self._posted = -math.inf

    def extracting(self) -> None:
        self._post('Extracting')

    def downloading(self, d: Mapping[str, Any]) -> None:
        if d['status'] == 'finished':
            self._streams += 1
            self._posted = -math.inf
            return
        if d['status'] != 'downloading' or (now := time.monotonic()) - self._posted < 1:
            return
        self._posted = now

        done = d.get('downloaded_bytes') or 0
        if total := d.get('total_bytes') or d.get('total_bytes_estimate'):
            text = f'{done * 100 // total}% of {megabytes(total)}'
        else:
            text = megabytes(done)
        if speed := d.get('speed'):
            text += f' at {megabytes(speed)}/s'
        self._post(f'Downloading stream {self._streams + 1}: {text}')

    def postprocessing(self, d: Mapping[str, Any]) -> None:
        if d['status'] == 'started' and (step := POSTPROCESSING.get(d['postprocessor'])):
            self._post(step)


def _never() -> bool:
    return False


# The running download, which `extract` sets.
_steps = Steps(lambda _: None)
_stopped: Callable[[], bool] = _never


# yt-dlp calls this after every block of a download, and `_backoff` before every
# retry, so a download ends within two socket timeouts of `_stopped` turning true.
def _stop_if_asked() -> None:
    from yt_dlp.utils import DownloadCancelled

    if _stopped():
        raise DownloadCancelled('the download is stopped')


def _backoff(n: int) -> float:
    _stop_if_asked()
    return min(2**n, 30)


def _on_progress(d: Mapping[str, Any]) -> None:
    _stop_if_asked()
    _steps.downloading(d)


def _on_postprocess(d: Mapping[str, Any]) -> None:
    _steps.postprocessing(d)


def _rehosting(host: str) -> PostProcessor:
    from urllib.parse import urlsplit, urlunsplit

    from yt_dlp.postprocessor.common import PostProcessor

    class Rehost(PostProcessor):
        def run(self, information):
            for f in cast(list[dict[str, Any]], information.get('formats') or ()):
                url = urlsplit(f['url'])
                if BILIBILI_HOSTS.fullmatch(url.netloc):
                    f['url'] = urlunsplit(url._replace(netloc=host))
            return [], information

    return Rehost()


def create_ytdlp(options: Mapping[str, object]) -> YoutubeDL:
    '''A YoutubeDL under the shared settings, with `options` added over them.'''
    from yt_dlp import YoutubeDL

    debug = log.isEnabledFor(logging.DEBUG)
    # Do not pass 'logger' here, or progress bars will break.
    opts: dict[str, object] = {
        'quiet': not debug,
        'noprogress': not debug,
        'verbose': debug,
        # The library defaults to no retries, unlike the CLI.
        'retries': 10,
        'fragment_retries': 10,
        'retry_sleep_functions': {'http': _backoff, 'fragment': _backoff},
        'progress_hooks': (_on_progress,),
        'postprocessor_hooks': (_on_postprocess,),
        # Bilibili's CDN answers a request without a Range header with HTTP 567.
        'http_chunk_size': 10 << 20,
        # Disable the extractors that accept any host to prevent SSRF.
        'allowed_extractors': ('default', '-generic', '-mediasite.*'),
    }

    if COOKIE_FILE:
        if os.path.exists(COOKIE_FILE):
            log.info('Using cookie file for yt-dlp: %s', COOKIE_FILE)
            opts['cookiefile'] = COOKIE_FILE
        else:
            log.error('Specified YT_DLP_COOKIE_FILE does not exist: %s', COOKIE_FILE)

    # The stubs of yt-dlp lack the 'http' key of 'retry_sleep_functions'.
    ydl = YoutubeDL(cast(Any, opts | dict(options)))
    if BILIBILI_HOST:
        ydl.add_post_processor(_rehosting(BILIBILI_HOST), when='pre_process')
    return ydl


def extract(
    ydl: YoutubeDL, url: str, post: Report, stopped: Callable[[], bool] = _never
) -> dict[str, Any]:
    '''Downloads `url` with `ydl`, passes each step and the progress of each
    stream to `post`, and ends once `stopped` holds.'''
    global _steps, _stopped
    _steps, _stopped = Steps(post), stopped
    _steps.extracting()
    if not (info := ydl.extract_info(url)):
        raise RuntimeError('yt-dlp returned no info')
    return cast(dict[str, Any], info)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog='python -m inoue.yt_download',
        description='Download a video at its best quality into the working directory.',
        epilog='YT_DLP_COOKIE_FILE and BILIBILI_CDN_HOST in the environment work as for /yt.',
    )
    parser.add_argument('text', nargs='+', help='a link or an ID of the video, as /yt takes')
    if (parsed := extract_url(' '.join(parser.parse_args().text))) is None:
        parser.error('no link or ID of a video in the text')
    create_ytdlp({'quiet': False, 'noprogress': False}).download([parsed[0]])


if __name__ == '__main__':
    main()
