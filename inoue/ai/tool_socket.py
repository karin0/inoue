import asyncio
import contextlib
import json
import os
import shlex
import sys
import tempfile

from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import Client

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from mcp.server import Server

COMMAND = 'inoue'
CLIENT = Path('inoue/ai/tool_client.py').resolve()
# `COMMAND DOCS` prints the guides to pages and widgets, which the client does
# without a tool of the session.
DOCS = 'docs'
# A request holds the arguments of one call, such as the text of a message.
REQUEST_LIMIT = 1 << 24
# The characters of the arguments and of the result that the line of a call shows.
SHOWN_CHARS = 200
# Whether a command called the running tool. A command reads the result without
# the context of the session.
FROM_COMMAND: ContextVar[bool] = ContextVar('FROM_COMMAND', default=False)


def _cut(text: str) -> str:
    return text if len(text) <= SHOWN_CHARS else f'{text[:SHOWN_CHARS]}…'


def _shown(result: dict[str, Any] | None) -> str:
    if result is None:
        return ' cancelled'
    texts = [block.get('text', block['type']) for block in result['content']]
    text = _cut(json.dumps('\n'.join(texts), ensure_ascii=False))
    return f' failed: {text}' if result['isError'] else f': {text}'


async def call(server: Server[Any], name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    '''Calls the tool `name` of `server` with `arguments`, and returns the result
    as the MCP gives it.'''
    # The client reaches the tool through the server like Claude Code, so the
    # server checks the arguments and turns an exception into an error result.
    async with Client(server) as client:
        result = await client.call_tool(name, arguments)
    content = [
        block.model_dump(mode='json', by_alias=True, exclude_none=True) for block in result.content
    ]
    return {'content': content, 'isError': result.is_error}


async def _serve(
    server: Server[Any],
    called: Callable[[str], None],
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
):
    '''Answers the one call of a connection, cancels the call once the command
    closes the connection, and describes the call to `called`.'''
    request = json.loads(await reader.readline())
    name, arguments = request['tool'], request['arguments']
    FROM_COMMAND.set(True)
    called_tool = asyncio.create_task(call(server, name, arguments))
    closed = asyncio.create_task(reader.read())
    result = None
    try:
        await asyncio.wait((called_tool, closed), return_when=asyncio.FIRST_COMPLETED)
        if called_tool.done():
            result = called_tool.result()
            writer.write(json.dumps(result).encode() + b'\n')
            await writer.drain()
    finally:
        called_tool.cancel()
        closed.cancel()
        await asyncio.gather(called_tool, closed, return_exceptions=True)
        writer.close()
        shown = _cut(json.dumps(arguments, ensure_ascii=False))
        called(f'[{COMMAND} {name} {shown}{_shown(result)}]')


@contextlib.asynccontextmanager
async def serving(server: Server[Any], called: Callable[[str], None]) -> AsyncGenerator[str]:
    '''Serves the tools of `server` to the executable `COMMAND` of a directory,
    and yields the directory, which only this user reaches. `called` gets a line
    that describes each call once it ends.'''
    with tempfile.TemporaryDirectory() as directory:
        socket = os.path.join(directory, 'socket')
        command = Path(directory, COMMAND)
        argv = (sys.executable, '-I', str(CLIENT), socket, COMMAND)
        command.write_text(f'#!/bin/sh\nexec {shlex.join(argv)} "$@"\n')
        command.chmod(0o700)
        # The group ends once every call has ended and `called` has its line.
        async with asyncio.TaskGroup() as calls:
            listener = await asyncio.start_unix_server(
                lambda reader, writer: calls.create_task(_serve(server, called, reader, writer)),
                socket,
                limit=REQUEST_LIMIT,
            )
            try:
                yield directory
            finally:
                listener.close()
                listener.close_clients()
                await listener.wait_closed()
