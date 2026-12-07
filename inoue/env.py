import os
import sys

from types import MappingProxyType
from typing import TYPE_CHECKING

from telegram.constants import MessageLimit

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping

ME = os.environ['ME']
ME_LOWER = ME.lower()

USER_ID = int(os.environ['USER_ID'])
CHAN_ID = int(os.environ['CHAN_ID'])
GROUP_ID = int(os.environ['GROUP_ID'])


def encode_id(chat_id: int) -> str:
    if chat_id == USER_ID:
        return 'u'
    if chat_id == CHAN_ID:
        return 'c'
    if chat_id == GROUP_ID:
        return 'g'
    return f'G{chat_id}'


def list_env(key: str, sep: str = ',') -> tuple[str, ...]:
    if val := os.environ.get(key):
        return tuple(r for s in val.split(sep) if (r := s.strip()))
    return ()


def load_ids(key: str) -> tuple[int, ...]:
    return tuple(int(x) for x in list_env(key))


VISITOR_USER_IDS = frozenset(load_ids('VISITOR_USER_IDS'))
IGNORE_CHAT_IDS = frozenset(load_ids('IGNORE_CHAT_IDS'))

# The bots whose agents exchange texts with the agents of this one.
REMOTE_AGENT_BOTS = tuple(n.removeprefix('@') for n in list_env('REMOTE_AGENT_BOTS'))
# The key that signs the messages between these bots and this one.
REMOTE_AGENT_KEY = os.environ['REMOTE_AGENT_KEY'].encode() if REMOTE_AGENT_BOTS else b''

LOG_THREAD_ID = int(os.environ.get('LOG_THREAD_ID', 0)) or None

DB_FILE = os.environ.get('DB_FILE', ME_LOWER + '.db')
LOCK_FILE = ME_LOWER + '.pid'

MAX_TEXT_LENGTH = MessageLimit.MAX_TEXT_LENGTH

MEDIA_STAGING_CHAT_ID = int(os.environ['MEDIA_STAGING_CHAT_ID'])
MEDIA_STAGING_MESSAGE_THREAD_ID = int(os.environ.get('MEDIA_STAGING_MESSAGE_THREAD_ID', 0)) or None

# The chats of `USER_ID`, who sees every message there.
TRUSTED_IDS = frozenset(
    (USER_ID, CHAN_ID, GROUP_ID, MEDIA_STAGING_CHAT_ID, *load_ids('TRUSTED_IDS'))
)

# PTB reads `PTB_TIMEDELTA` on every access to a duration, after `confine` runs.
_KEPT = frozenset(
    ('PATH', 'HOME', 'USER', 'LANG', 'TZ', 'DBUS_SESSION_BUS_ADDRESS', 'PTB_TIMEDELTA')
)


def ai_env(environ: Mapping[str, str]) -> Mapping[str, str]:
    '''The variables `AI_ENV_<NAME>` of `environ`, which only Claude Code and the
    commands of its shell tool get, as `<NAME>`.'''
    return MappingProxyType(
        {k.removeprefix('AI_ENV_'): v for k, v in environ.items() if k.startswith('AI_ENV_')}
    )


AI_ENV = ai_env(os.environ)


def confine(environ: MutableMapping[str, str]):
    '''Keeps only the variables of the user's paths, locale and session bus,
    and `PTB_TIMEDELTA`, since the rest of the configuration holds secrets and
    every child process inherits the environment. It also removes the virtual
    environment of the interpreter from `PATH`, so a child runs the system's
    Python, and takes the `CLAUDE_CONFIG_DIR` of `ai_env`, where Claude Code
    keeps the transcripts that inoue reads.'''
    config = ai_env(environ).get('CLAUDE_CONFIG_DIR')
    for k in [k for k in environ if k not in _KEPT and not k.startswith(('XDG_', 'LC_'))]:
        del environ[k]
    if config is not None:
        environ['CLAUDE_CONFIG_DIR'] = config
    if sys.prefix != sys.base_prefix:
        venv = os.path.join(sys.prefix, 'bin')
        environ['PATH'] = os.pathsep.join(p for p in environ['PATH'].split(os.pathsep) if p != venv)
