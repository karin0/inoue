import asyncio
import contextlib
import socket

from typing import TYPE_CHECKING

import pytest

from aiohttp import web
from aiohttp.test_utils import TestServer
from telegram import InputFile
from telegram.error import NetworkError, TimedOut
from telegram.request import RequestData
from telegram.request._requestparameter import RequestParameter

from bot.request import AiohttpRequest

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


async def echo(request: web.Request) -> web.Response:
    fields: dict[str, object] = {}
    for name, value in (await request.post()).items():
        match value:
            case web.FileField():
                fields[name] = [value.filename, value.content_type, value.file.read().decode()]
            case _:
                fields[name] = value
    return web.json_response(fields)


async def slow(_: web.Request) -> web.Response:
    await asyncio.sleep(0.3)
    return web.Response()


@contextlib.asynccontextmanager
async def serving() -> AsyncGenerator[str]:
    '''The address of a server that answers `echo` and `slow`.'''
    app = web.Application()
    app.router.add_post('/echo', echo)
    app.router.add_post('/slow', slow)
    async with TestServer(app) as server:
        yield str(server.make_url('/'))


def upload() -> RequestData:
    file = InputFile(b'abc', filename='sticker')
    file.mimetype = 'image/webp'
    return RequestData(
        [
            RequestParameter.from_input('chat_id', 7),
            RequestParameter.from_input('document', file),
        ]
    )


async def test_a_request_sends_its_parameters_and_its_files_with_their_mime_types():
    async with serving() as url, AiohttpRequest(pool_size=1, timeout=1) as r:
        status, body = await r.do_request(f'{url}echo', 'POST', upload())
    assert status == 200
    assert r.parse_json_payload(body) == {
        'chat_id': '7',
        'document': ['sticker', 'image/webp', 'abc'],
    }


async def test_a_request_times_out_after_the_timeout():
    async with serving() as url, AiohttpRequest(pool_size=1, timeout=0.1) as r:
        with pytest.raises(TimedOut):
            await r.do_request(f'{url}slow', 'POST', RequestData())


async def test_a_request_with_files_waits_for_the_upload_timeout():
    async with serving() as url, AiohttpRequest(pool_size=1, timeout=0.1, upload_timeout=1) as r:
        status, _ = await r.do_request(f'{url}slow', 'POST', upload())
    assert status == 200


async def test_the_read_timeout_of_a_call_replaces_the_timeout():
    async with serving() as url, AiohttpRequest(pool_size=1, timeout=0.1) as r:
        status, _ = await r.do_request(f'{url}slow', 'POST', None, read_timeout=1)
    assert status == 200


async def test_a_refused_connection_is_a_network_error():
    # A bound socket that does not listen refuses every connection.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        async with AiohttpRequest(pool_size=1, timeout=1) as r:
            with pytest.raises(NetworkError, match='ClientConnectorError'):
                await r.do_request(f'http://127.0.0.1:{sock.getsockname()[1]}/', 'POST')


def test_a_request_built_outside_a_loop_works_in_each_loop_that_initializes_it():
    r = AiohttpRequest(pool_size=1, timeout=1)

    async def use() -> int:
        async with serving() as url, r:
            return (await r.do_request(f'{url}echo', 'POST', RequestData()))[0]

    assert asyncio.run(use()) == 200
    assert asyncio.run(use()) == 200
