import sys

import pytest

from inoue.env import ai_env, confine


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


def test_confine_gives_inoue_the_config_directory_of_claude_code(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(sys, 'base_prefix', sys.prefix)
    environ = {'PATH': '/usr/bin', 'AI_ENV_CLAUDE_CONFIG_DIR': '/cfg', 'CLAUDE_CONFIG_DIR': '/x'}
    confine(environ)
    assert environ == {'PATH': '/usr/bin', 'CLAUDE_CONFIG_DIR': '/cfg'}


def test_only_the_ai_env_variables_reach_claude_under_their_own_names():
    environ = {'AI_ENV_GIT_CONFIG_GLOBAL': '/app/gitconfig', 'GIT_CONFIG_GLOBAL': '/home/u/g'}
    assert ai_env(environ) == {'GIT_CONFIG_GLOBAL': '/app/gitconfig'}
