import logging

import pytest

from inoue.log import log, notify


def test_a_dependency_logs_from_warning_up():
    dependency = logging.getLogger('mcp.server.lowlevel')
    assert not dependency.isEnabledFor(logging.INFO)
    assert dependency.isEnabledFor(logging.WARNING)


@pytest.mark.parametrize('name', [log.name, 'inoue.store', 'bot', 'claude_agent_sdk'])
def test_the_loggers_that_follow_the_switches_log_from_info_up(name: str):
    assert logging.getLogger(name).isEnabledFor(logging.INFO)


@pytest.mark.parametrize('name', [log.name, 'inoue.store', 'bot'])
def test_a_warning_of_inoue_or_the_bot_notifies_once(monkeypatch: pytest.MonkeyPatch, name: str):
    emitted: list[logging.LogRecord] = []
    monkeypatch.setattr(notify, 'emit', emitted.append)
    logging.getLogger(name).warning('warned')
    assert [r.getMessage() for r in emitted] == ['warned']
