from unittest.mock import MagicMock

import pytest

from inoue import commands
from inoue.db import db

KEYS = ('G-100-1', 'G7-1', 'g-1', 'pm-a', 'PM-b', 'x-1')


@pytest.fixture
def keys():
    with db.conn:
        db.conn.execute('DELETE FROM KV;')
    for key in KEYS:
        db[key] = ''


@pytest.mark.usefixtures('keys')
def test_a_prefix_counts_and_lists_the_keys_of_its_own_case():
    assert db.count_prefix('G') == 2
    assert db.count_prefix('g-') == 1
    assert list(db.iter_prefix('pm-')) == ['pm-a']


@pytest.mark.usefixtures('keys')
def test_greet_counts_each_known_prefix_and_shows_any_other(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(commands, 'greeting', lambda: '')
    monkeypatch.setattr(commands, 'hitokoto', lambda: '')
    monkeypatch.setattr(commands, 'agents', lambda: ['claw: running', 'paw: closes at 11-11 19:10'])
    text, _ = commands.stats(MagicMock(name='me'))
    counts = 'r: 0, pm: 1, ai: 0, u: 0, c: 0, g: 1, G: 2, PM: 1, x: 1'
    assert f'{counts}\nclaw: running\npaw: closes at 11-11 19:10```' in text
