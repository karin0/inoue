import sys

import pytest

from inoue.env import confine


def test_confine_keeps_paths_and_locale_and_drops_secrets_and_the_venv(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(sys, 'prefix', '/app/.venv')
    monkeypatch.setattr(sys, 'base_prefix', '/usr')
    environ = {
        'PATH': '/app/.venv/bin:/usr/bin:./bin',
        'HOME': '/home/u',
        'TZ': 'Asia/Tokyo',
        'LC_ALL': 'C.UTF-8',
        'XDG_RUNTIME_DIR': '/run/user/1000',
        'PTB_TIMEDELTA': 'true',
        'TELEGRAM_BOT_TOKEN': 'token',
        'TELETHON_API_HASH': 'hash',
        'VIRTUAL_ENV': '/app/.venv',
    }
    confine(environ)
    assert environ == {
        'PATH': '/usr/bin:./bin',
        'HOME': '/home/u',
        'TZ': 'Asia/Tokyo',
        'LC_ALL': 'C.UTF-8',
        'XDG_RUNTIME_DIR': '/run/user/1000',
        'PTB_TIMEDELTA': 'true',
    }


def test_confine_keeps_the_path_of_an_interpreter_outside_a_venv(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(sys, 'base_prefix', sys.prefix)
    environ = {'PATH': f'{sys.prefix}/bin:/usr/bin'}
    confine(environ)
    assert environ == {'PATH': f'{sys.prefix}/bin:/usr/bin'}
