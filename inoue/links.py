'''Finds the link of a video in a text, where a bare ID of a video stands for its link.'''

import re
import string

from .voice_args import VOICE

REG_URL = re.compile(
    r'(?:(?:https?|voice)://|(www\.))([-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*))'
)

CANONICAL_KEEP_QUERY = frozenset(('v', 'list', 't', 'index', 'p'))


def canonicalize_url(url: str) -> str:
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    u = urlparse(url)
    qs = [
        (k, v) for k, v in parse_qsl(u.query) if k in CANONICAL_KEEP_QUERY and (k, v) != ('p', '1')
    ]
    qs.sort()
    return urlunparse(u._replace(query=urlencode(qs), fragment='', scheme='https')).rstrip('#/?')


def matched_url(m: re.Match) -> str:
    url = ''.join(s for s in m.groups() if s is not None)
    return canonicalize_url('https://' + url)


BASE58_CHARS = frozenset(string.ascii_letters + string.digits) - frozenset('0OIl')
YT_CHARS = frozenset(string.ascii_letters + string.digits + '-_')


def restore_url(s: str) -> str | None:
    '''The URL of a bare video ID. A YouTube ID must mix cases and an av number must
    have five digits, so a word such as `information` or a codec such as `av1` is
    no ID.'''
    # Bilibili tells the cases apart only after the prefix of an ID.
    if len(s) > 6 and s[:2].lower() == 'av' and s[2] != '0' and s[2:].isdigit():
        return 'https://www.bilibili.com/video/av' + s[2:]

    if len(s) == 12 and s[:3].upper() == 'BV1' and all(c in BASE58_CHARS for c in s[3:]):
        return 'https://www.bilibili.com/video/BV' + s[2:]

    if (
        len(s := s.rstrip('=')) == 11
        and all(c in YT_CHARS for c in s)
        and any(c.isupper() for c in s)
        and any(c.islower() for c in s)
    ):
        return 'https://www.youtube.com/watch?v=' + s


def extract_url(text: str) -> tuple[str, str] | None:
    if not (parts := text.split(None, 1)):
        return None

    if (url := restore_url(parts[0])) is not None:
        return url, parts[1] if len(parts) > 1 else ''

    def repl(m: re.Match) -> str:
        nonlocal url
        url = matched_url(m)
        if m.string[m.start()] == 'v':
            return VOICE
        return ''

    left = REG_URL.sub(repl, text.strip(), count=1)
    if url is not None:
        return url, left.strip()
