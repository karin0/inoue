from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram.constants import BotCommandLimit

from bot import Responder, command, commands
from inoue.commands import set_commands
from inoue.db import db


async def test_menu_describes_each_command_by_its_docstring_or_template():
    long = '/run ' + 'x' * 300
    db.set_command('st', '/run git status')
    db.set_command('long', long)
    bot = MagicMock(set_my_commands=AsyncMock())
    try:
        await set_commands(bot)
    finally:
        db.del_command('st')
        db.del_command('long')

    menus = {
        getattr(scope, 'chat_id', None): dict(cmds)
        for (cmds, scope), _ in bot.set_my_commands.call_args_list
    }
    assert menus[None]['whoami'] == 'Shows your Telegram user info'
    assert 'greet' not in menus[None]
    private = menus[111]
    assert private['greet'] == 'Shows a greeting and the database stats'
    assert private['st'] == '/run git status'
    assert len(private['long']) == BotCommandLimit.MAX_DESCRIPTION
    assert private['long'].startswith(long[:200])


def test_command_without_docstring_is_refused():
    async def handle_nodoc(rs: Responder): ...

    with pytest.raises(ValueError, match='docstring'):
        command(handle_nodoc)
    assert 'nodoc' not in commands
