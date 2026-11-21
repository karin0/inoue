from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram.constants import BotCommandLimit
from telegram.error import BadRequest

from bot import Responder, command, commands
from inoue.commands import set_commands
from inoue.db import db
from inoue.misc import handle_md
from tests.fakes import FakeResponder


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


class _Refusing(FakeResponder):
    async def reply_rich(self, text: str, *, html: bool = False, quote=None):
        raise BadRequest("Can't parse entities")


async def test_md_sends_the_text_after_the_command_as_a_rich_message():
    rs = FakeResponder('/md **bold**\n\n- item')
    await handle_md(rs, rs.get_arg())
    assert rs.rich == ['**bold**\n\n- item']
    assert rs.replies == []

    rs = FakeResponder('/md')
    await handle_md(rs, rs.get_arg())
    assert rs.replies[0][0] == 'Usage: /md <markdown>'

    rs = FakeResponder('/md x')
    rs.rich = None
    await handle_md(rs, rs.get_arg())
    assert rs.replies[0][0] == 'This reply cannot be a rich message.'

    rs = _Refusing('/md x')
    await handle_md(rs, rs.get_arg())
    assert rs.replies[0][0] == "Telegram refused the markdown: Can't parse entities"
