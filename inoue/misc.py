import os

from pathlib import Path
from typing import TYPE_CHECKING

from telegram.error import BadRequest

from bot import DocumentPayload, MessageArg, Responder, command

from .text import pre_block

if TYPE_CHECKING:
    from collections.abc import Iterable


def parse_sort(arg: str) -> Iterable[int]:
    last = None
    for x in arg.split():
        if last and len(x) < len(last):
            # last = 10086, x = 89 -> out = 10089
            x = last[: len(last) - len(x)] + x
        last = x
        yield int(x)


@command(public=True)
def handle_sort(rs: Responder, arg: MessageArg):
    '''Sorts a list of numbers'''
    if not arg:
        return rs.reply_cached('Usage: /sort 114 514 1919 810 ...')
    res = '\n'.join(str(x) for x in sorted(parse_sort(arg)))
    return rs.reply_cached(*pre_block(res))


@command(public=True)
async def handle_md(rs: Responder, arg: MessageArg):
    '''Sends the text as a rich message of markdown'''
    if not arg:
        return await rs.reply_cached('Usage: /md <markdown>')
    if not rs.takes_rich():
        return await rs.reply_cached('This reply cannot be a rich message.')
    try:
        await rs.reply_rich(arg)
    except BadRequest as e:
        await rs.reply_cached(f'Telegram refused the markdown: {e.message}')


@command('fetch')
def reply_file(rs: Responder, path: MessageArg):
    '''Sends a file on the host'''
    if not path:
        return rs.reply_cached('Usage: /fetch <file path>')

    size = os.path.getsize(path)
    if size > 20 << 20:
        return rs.reply_cached(f'File too large: {size} bytes')

    filename = os.path.basename(path)
    if not os.path.splitext(filename)[1]:
        filename += '.txt'

    return rs.reply(path, media=DocumentPayload(Path(path), filename=filename))
