import asyncio
import base64
import functools
import json
import os
import secrets
import time

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict
from urllib.parse import parse_qsl

from aiohttp import web
from claude_agent_sdk import tool
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from bot import bot, create_task
from inoue.db import db
from inoue.env import USER_ID, VISITOR_USER_IDS
from inoue.log import log
from inoue.text import tilde

from . import notify, shell
from .agents import place_of
from .chat_tools import AgentKey
from .tool_socket import COMMAND, DOCS

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from claude_agent_sdk import SdkMcpTool

    from .chat_tools import ToolResult

# Runs a turn of an agent about a `notify` text that the `on_request` of a
# page returned, and returns whether it ended without an error.
type Turn = Callable[[notify.Agent, str, Source], Coroutine[object, object, bool]]
# The agent that published a page, the file and the `on_request` of the page.
type Page = tuple[AgentKey, str, str | None]


def _address(listen: str) -> tuple[str, int]:
    host, _, port = listen.rpartition(':')
    return host, int(port)


# The address that serves the main Mini App of the bot, as `<host>:<port>`.
LISTEN = None if (a := os.environ.get('AI_PAGE_LISTEN')) is None else _address(a)
# Telegram opens this document, which fetches the page with the init data.
LOADER = Path('inoue/ai/page.html').read_bytes()
# Telegram signs the init data of every bot with this key, so a holder of the
# bot's token cannot forge them.
TELEGRAM_KEY = Ed25519PublicKey.from_public_bytes(
    bytes.fromhex('e7bf03a2fa4602af4580703d88dda5bb59f32ed8b02a56c187fe7d34caed242d')
)
# A page that stays open sends the init data of its opening.
AUTH_SECS = 3 * 3600
REQUEST_SECS = 10
REQUEST_BYTES = 1 << 20
# A request waits this long for the request of an agent that its `wait` asks
# for.
WAIT_SECS = 100

# The `on_request` of a page reads the files that the request before it wrote.
_lock = asyncio.Lock()
# The responses of each page that wait for the `result` of a request of an
# agent.
_waiting: dict[str, set[asyncio.Future[object]]] = {}


class PageArgs(TypedDict):
    path: str
    on_request: NotRequired[str]


def page_tool(cwd: str, agent: AgentKey, allowed: Callable[[], bool]) -> SdkMcpTool[PageArgs]:
    who = f'page: {agent}'

    # `docs.py` prints `page.md` beside this file.
    @tool(
        'page',
        "Publish the HTML file at `path` as a page of the bot's Mini App, with the optional "
        f'`on_request`, and return its link. `{COMMAND} {DOCS} page` in a shell command prints '
        'the guide to writing one.',
        PageArgs,
    )
    async def page(args: PageArgs) -> ToolResult:
        path = os.path.abspath(shell.host_file(cwd, args['path'], who, allowed=allowed()))
        on_request = (
            None
            if (e := args.get('on_request')) is None
            else shell.executable(cwd, e, who, allowed=allowed())
        )
        id = db.set_ai_page(secrets.token_urlsafe(16), agent, path, on_request)
        log.info('%s: %s', who, args)
        return {'content': [{'type': 'text', 'text': f'{_link()}{id}'}]}

    return page


def _link() -> str:
    return f'https://t.me/{bot.bot.username}?startapp='


def page_of(id: str) -> Page | None:
    '''The agent, the file and the `on_request` of the page `id`.'''
    if (row := db.ai_page(id)) is None:
        return None
    owner, path, on_request = row
    return AgentKey(owner), path, on_request


def linked(url: str) -> Page | None:
    '''The page that `url` links.'''
    return page_of(url.removeprefix(link)) if url.startswith(link := _link()) else None


def source(url: str, agent: AgentKey) -> Source | None:
    '''The page that `url` links, which `agent` published.'''
    if (page := linked(url)) is None or page[0] != agent:
        return None
    return Source(url.removeprefix(_link()), page[1])


def opened(init_data: str) -> tuple[str, notify.Person]:
    '''The `start_param` of `init_data`, which Telegram signed for this bot at
    most `AUTH_SECS` ago, and the person who opened the page.'''
    try:
        fields = dict(parse_qsl(init_data, keep_blank_values=True))
        signature = fields.pop('signature')
        fields.pop('hash', None)
        lines = '\n'.join(f'{k}={v}' for k, v in sorted(fields.items()))
        TELEGRAM_KEY.verify(
            base64.urlsafe_b64decode(signature + '=' * (-len(signature) % 4)),
            f'{bot.bot.id}:WebAppData\n{lines}'.encode(),
        )
        age = time.time() - int(fields['auth_date'])
        person = notify.Person.of(json.loads(fields['user']))
    except (KeyError, ValueError, TypeError, InvalidSignature) as e:
        raise PermissionError(f'Invalid init data: {type(e).__name__}') from e
    if age > AUTH_SECS:
        raise PermissionError(f'Init data of {age:.0f} seconds ago')
    return fields.get('start_param', ''), person


def admitted(user: int, page: Page) -> bool:
    '''Whether the page opens for `user`: `USER_ID`, or the visitor whose
    private chat with `USER_ID` holds the agent of the page, since the id of
    a private chat is that of its peer.'''
    return user == USER_ID or user in VISITOR_USER_IDS and user == place_of(page[0])[0]


def _page(request: web.Request) -> tuple[str, Page, notify.Person]:
    '''The id and the row of the page that `request` opened, and the person
    who opened it.'''
    try:
        id, person = opened(request.headers.get('Authorization', '').removeprefix('tma '))
    except PermissionError as e:
        # Every host of the network reaches this address.
        log.info('page: refused: %s', e)
        raise web.HTTPUnauthorized(text='Open this page from its link in Telegram.') from e
    if (page := page_of(id)) is None:
        raise web.HTTPNotFound(text='No such page.')
    if not admitted(person.id, page):
        log.info('page: refused: %s to user %d', id, person.id)
        raise web.HTTPUnauthorized(text='Open this page from its link in Telegram.')
    return id, page, person


async def _loader(_: web.Request) -> web.Response:
    return web.Response(body=LOADER, content_type='text/html', charset='utf-8')


async def _html(request: web.Request) -> web.Response:
    _, (_, path, _), _ = _page(request)
    try:
        html = Path(path).read_bytes()
    except OSError as e:
        raise web.HTTPNotFound(text='The file of this page is gone.') from e
    return web.Response(body=html, content_type='text/html', charset='utf-8')


async def _answer(
    on_request: str, stdin: dict[str, object], owner: AgentKey, tools: notify.Tools
) -> tuple[object, dict[notify.Agent, str], bool]:
    '''The `result` of `on_request` for `stdin`, its `notify` texts as
    `notify.texts` gives them for the agent `owner` of the page, and its
    `wait`.'''
    match await shell.ask(on_request, stdin, REQUEST_SECS, tools(owner)):
        case {'wait': bool(wait), **rest}:
            pass
        case {**rest}:
            wait = False
    raw = rest.pop('notify', None)
    if rest.keys() <= {'result'}:
        return rest.get('result'), notify.texts(raw, owner), wait
    raise ValueError(f'Invalid output: {rest}')


async def _respond(
    page: Page, body: str, tools: notify.Tools, by: notify.Person | None
) -> tuple[object, dict[notify.Agent, str], bool]:
    '''`_answer` for the request with `body` that the person `by` sends from
    `page`, or a screenshot without `by`.'''
    owner, path, on_request = page
    if on_request is None:
        raise web.HTTPNotFound(text='This page takes no requests.')
    try:
        query = json.loads(body)
    except ValueError as e:
        raise web.HTTPBadRequest(text='The body is no JSON.') from e
    async with _lock:
        try:
            stdin = {'request': query, 'preview': by is None}
            if by is not None:
                stdin |= notify.requester(by)
            return await _answer(on_request, stdin, owner, tools)
        except ValueError as e:
            log.warning('page: %s: %s', tilde(path), e)
            raise web.HTTPInternalServerError(text='The request failed.') from e


async def screenshot_request(page: Page, tools: notify.Tools, body: str) -> web.Response:
    '''The response to the request with `body` that `page` sends in a
    screenshot, which starts no turn.'''
    try:
        result, _, _ = await _respond(page, body, tools, None)
    except web.HTTPException as e:
        return e
    return web.json_response({'result': result})


@dataclass(frozen=True, slots=True)
class Source:
    '''The page whose `on_request` started a turn, and whether the response
    to the request that started the turn waits for a request of an agent.'''

    id: str
    path: str
    wait: bool = False

    async def request(
        self, query: object, by: notify.Agent, tools: notify.Tools
    ) -> dict[notify.Agent, str]:
        '''Sends `query` of the turn of the agent `by` to the `on_request` of
        the page, which calls `tools` and whose `result` the responses that
        wait take, and returns the `notify` texts for the other agents.'''
        page = page_of(self.id)
        # The bot keeps the row of every published page.
        assert page is not None
        if (on_request := page[2]) is None:
            raise ValueError('This page takes no requests.')
        notify.admit(self.id, by)
        stdin = {'request': query, 'preview': False, **notify.requester(by)}
        async with _lock:
            result, woken, _ = await _answer(on_request, stdin, page[0], tools)
        for response in _waiting.pop(self.id, ()):
            response.set_result(result)
        return notify.started(self.id, woken, by)


async def _request(turn: Turn, tools: notify.Tools, request: web.Request) -> web.Response:
    id, page, person = _page(request)
    notify.admit(id, person)
    result, woken, wait = await _respond(page, await request.text(), tools, person)
    tasks = [
        create_task(turn(agent, text, Source(id, page[1], wait))) for agent, text in woken.items()
    ]
    if wait:
        result = await _wait(id, result, tasks)
    return web.json_response({'result': result})


async def _wait(id: str, result: object, turns: list[asyncio.Task[bool]]) -> object:
    '''The `result` of the next request of an agent to the page `id`, or
    `result` once the `turns` that the waiting request started have ended
    without one.'''
    response = asyncio.get_running_loop().create_future()
    _waiting.setdefault(id, set()).add(response)
    # The turns go on after the request stops waiting for them.
    ended = [asyncio.gather(*turns, return_exceptions=True)] if turns else []
    try:
        await asyncio.wait(
            (response, *ended), timeout=WAIT_SECS, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        # A request of an agent takes the responses of the page with it.
        if response in (waiting := _waiting.get(id, set())):
            waiting.remove(response)
            if not waiting:
                del _waiting[id]
    if response.done():
        return response.result()
    if not (turns and all(turn.done() for turn in turns)):
        raise web.HTTPGatewayTimeout(text='No agent sent a request in time.')
    if any(turn.cancelled() or turn.exception() is not None or not turn.result() for turn in turns):
        raise web.HTTPInternalServerError(text='The turn failed.')
    return result


class Server:
    '''Serves the pages at an address, where the `on_request` of a page calls
    `tools`, and runs `turn` about each `notify` text of a request.'''

    __slots__ = ('_address', '_runner')

    def __init__(self, address: tuple[str, int], turn: Turn, tools: notify.Tools):
        app = web.Application(client_max_size=REQUEST_BYTES)
        app.add_routes(
            (
                web.get('/', _loader),
                web.post('/page', _html),
                web.post('/request', functools.partial(_request, turn, tools)),
            )
        )
        self._address = address
        self._runner = web.AppRunner(app, access_log=None)

    async def start(self) -> int:
        '''Starts to listen, and returns the port.'''
        await self._runner.setup()
        await web.TCPSite(self._runner, *self._address).start()
        return self._runner.addresses[0][1]

    async def stop(self):
        await self._runner.cleanup()
