import logging

import pytest

from inoue.log import log


def test_a_dependency_logs_from_warning_up():
    dependency = logging.getLogger('mcp.server.lowlevel')
    assert not dependency.isEnabledFor(logging.INFO)
    assert dependency.isEnabledFor(logging.WARNING)


@pytest.mark.parametrize('name', [log.name, 'inoue.store', 'bot', 'claude_agent_sdk'])
def test_the_loggers_that_follow_the_switches_log_from_info_up(name: str):
    assert logging.getLogger(name).isEnabledFor(logging.INFO)
