import asyncio
import base64
import contextlib
import json
import sys
import time

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlencode

import aiohttp
import pytest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from playwright.async_api import async_playwright

from bot import env
from inoue.ai import notify, pages, shell
from inoue.ai.agents import GUEST_TOPIC
from inoue.ai.chat_tools import AgentKey
from inoue.db import db
from inoue.env import USER_ID

from .conftest import EAST, SOUTH, agent_at, agent_tools

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

BOT = 7
THREAD = 3
KEY = Ed25519PrivateKey.generate()
# Init data that Telegram signed in production for the bot 7342037359, as the
# tma.js documentation quotes them.
SAMPLE = (
    'user=%7B%22id%22%3A279058397%2C%22first_name%22%3A%22Vladislav%20%2B%20-%20%3F%20%5C%2F'
    '%22%2C%22last_name%22%3A%22Kibenko%22%2C%22username%22%3A%22vdkfrost%22%2C'
    '%22language_code%22%3A%22ru%22%2C%22is_premium%22%3Atrue%2C%22allows_write_to_pm%22%3Atrue'
    '%2C%22photo_url%22%3A%22https%3A%5C%2F%5C%2Ft.me%5C%2Fi%5C%2Fuserpic%5C%2F320%5C%2F'
    '4FPEE4tmP3ATHa57u6MqTDih13LTOiMoKoLDRG4PnSA.svg%22%7D'
    '&chat_instance=8134722200314281151&chat_type=private&auth_date=1733584787'
    '&signature=zL-ucjNyREiHDE8aihFwpfR9aggP2xiAo3NSpfe-p7IbCisNlDKlo7Kb6G4D0Ao2mBrSgEk4maLSdv6MLIlADQ'
    '&hash=2174df5b000556d044f3f020384e879c8efcab55ddea2ced4eb752e93e7080d6'
)
# Counts the requests in a file beside it, answers each with the request and
# the count, and notifies on the second.
COUNTER = '''
import json, pathlib, sys, time
q = json.load(sys.stdin)
f = pathlib.Path('count')
n = int(f.read_text()) + 1 if f.exists() else 1
time.sleep(0.1)
f.write_text(str(n))
out = {'result': {'request': q['request'], 'count': n}}
if n == 2:
    out['notify'] = 'two'
print(json.dumps(out))
'''
# Shows the result of a request that it sends as it loads.
PAGE = '''<p id="out">loading</p>
<script>
  const data = new URLSearchParams(location.hash.slice(1)).get('tgWebAppData');
  fetch('request', {
    method: 'POST',
    headers: { Authorization: `tma ${data}` },
    body: JSON.stringify({ tap: 1 }),
  })
    .then((response) => response.json())
    .then(({ result }) => {
      document.getElementById('out').textContent = `count ${result.count}`;
    });
</script>'''


def init_data(
    start: str | None = None, *, user: int = USER_ID, age: float = 0, bot: int = BOT
) -> str:
    '''Init data that `KEY` signs for `bot`.'''
    fields = {'auth_date': str(int(time.time() - age)), 'user': json.dumps({'id': user})}
    if start is not None:
        fields['start_param'] = start
    lines = '\n'.join(f'{k}={v}' for k, v in sorted(fields.items()))
    signature = KEY.sign(f'{bot}:WebAppData\n{lines}'.encode())
    fields['signature'] = base64.urlsafe_b64encode(signature).decode().rstrip('=')
    fields['hash'] = '0' * 64
    return urlencode(fields)


@pytest.fixture(autouse=True)
def _signer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pages, 'TELEGRAM_KEY', KEY.public_key())
    monkeypatch.setattr(pages.bot.bot, 'id', BOT)
    monkeypatch.setattr(pages.bot.bot, 'username', 'test_bot')
    monkeypatch.setattr(pages, '_lock', asyncio.Lock())
    monkeypatch.setattr(pages, '_waiting', {})
    # CI has no systemd user instance, so the handler runs without a scope.
    monkeypatch.setattr(shell, 'scope_argv', lambda _unit, _secs, command: ['bash', '-c', command])
    monkeypatch.setattr(shell, 'stop_scope', AsyncMock())


@pytest.fixture
def page(tmp_path: Path) -> tuple[str, Path, Path]:
    '''The id, the file and the `on_request` of a published page.'''
    (html := tmp_path / 'page.html').write_text(PAGE)
    (handler := tmp_path / 'handler').write_text(f'#!{sys.executable}\n{COUNTER}')
    handler.chmod(0o755)
    return (
        db.set_ai_page(f'id-{tmp_path.name}', agent_at(THREAD), str(html), str(handler)),
        html,
        handler,
    )


type Started = tuple[notify.Agent, str, pages.Source]


@contextlib.asynccontextmanager
async def serving(
    turn: Callable[[pages.Source], Awaitable[object]] | None = None,
) -> AsyncGenerator[tuple[str, list[Started]]]:
    '''The address of a running server, and the turns that it started, each
    of which runs `turn` with its page.'''
    started: list[Started] = []

    async def run(*args: *Started) -> bool:
        started.append(args)
        # A turn that returns False failed, as `Session.notified` reports it.
        return turn is None or await turn(args[2]) is not False

    server = pages.Server(('127.0.0.1', 0), run, agent_tools)
    port = await server.start()
    try:
        yield f'http://127.0.0.1:{port}/', started
    finally:
        await server.stop()


async def post(
    url: str, data: str | None, body: object = None, *, raw: bytes | None = None
) -> tuple[int, str]:
    headers = {} if data is None else {'Authorization': f'tma {data}'}
    payload = json.dumps(body).encode() if raw is None else raw
    async with (
        aiohttp.ClientSession() as session,
        session.post(url, headers=headers, data=payload) as response,
    ):
        return response.status, await response.text()


def test_the_guide_states_the_limits_of_a_request():
    guide = Path('inoue/ai/page.md').read_text()
    assert f'for {pages.AUTH_SECS // 3600} hours after it opens' in guide
    assert f'within {pages.REQUEST_SECS} seconds' in guide
    assert f'a timeout of {pages.WAIT_SECS} seconds' in guide
    assert f'at most {pages.REQUEST_BYTES >> 20} MiB' in guide


def test_init_data_that_telegram_signed_for_the_owner_give_their_start_param():
    owner = notify.Person(USER_ID, None, None)
    assert pages.opened(init_data('abc')) == ('abc', owner)
    assert pages.opened(init_data()) == ('', owner)


def test_the_signature_check_accepts_what_telegram_signed_in_production(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.undo()
    monkeypatch.setattr(pages.bot.bot, 'id', 7342037359)
    monkeypatch.setattr(pages, 'USER_ID', 279058397)
    monkeypatch.setattr(pages.time, 'time', lambda: 1733584787)
    assert pages.opened(SAMPLE) == (
        '',
        notify.Person(279058397, 'Vladislav + - ? / Kibenko', 'vdkfrost'),
    )
    with pytest.raises(PermissionError, match='InvalidSignature'):
        pages.opened(SAMPLE.replace('chat_type=private', 'chat_type=group'))


@pytest.mark.parametrize(
    ('data', 'reason'),
    [
        ('', 'KeyError'),
        ('auth_date=1&user=%7B%22id%22%3A111%7D', 'KeyError'),
        (init_data('abc').replace('abc', 'abd'), 'InvalidSignature'),
        (init_data('abc', bot=8), 'InvalidSignature'),
        (init_data('abc', age=pages.AUTH_SECS + 60), 'seconds ago'),
    ],
)
def test_other_init_data_are_refused(data: str, reason: str):
    with pytest.raises(PermissionError, match=reason):
        pages.opened(data)


async def test_a_page_opens_for_the_owner_and_for_the_visitor_of_the_chat_of_its_agent(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    visitor, stranger = USER_ID + 1, USER_ID + 2
    monkeypatch.setattr(pages, 'VISITOR_USER_IDS', frozenset({visitor, stranger}))
    db.set_ai_agent(visitor, GUEST_TOPIC, '/unused', 'guest', None)
    guest = AgentKey(cast('int', db.ai_session_key(visitor, GUEST_TOPIC)))
    own, _, handler = page
    (html := tmp_path / 'theirs.html').write_text(PAGE)
    theirs = db.set_ai_page('theirs', guest, str(html), str(handler))
    async with serving() as (url, _):
        assert await post(f'{url}page', init_data(theirs)) == (200, PAGE)
        assert await post(f'{url}page', init_data(theirs, user=visitor)) == (200, PAGE)
        assert (await post(f'{url}page', init_data(theirs, user=stranger)))[0] == 401
        # A page of the private chat opens for the owner alone.
        assert (await post(f'{url}page', init_data(own, user=visitor)))[0] == 401
        assert (await post(f'{url}page', init_data('none', user=visitor)))[0] == 404


async def test_the_page_tool_keeps_the_link_of_a_file_and_replaces_its_on_request(
    page: tuple[str, Path, Path], tmp_path: Path
):
    id, html, handler = page
    allowed = True
    tool = pages.page_tool(str(tmp_path), agent_at(THREAD + 1), lambda: allowed)

    result = await tool.handler({'path': 'page.html'})
    assert result['content'] == [{'type': 'text', 'text': f'https://t.me/test_bot?startapp={id}'}]
    assert db.ai_page(id) == (agent_at(THREAD + 1), str(html), None)

    await tool.handler({'path': str(html), 'on_request': 'handler'})
    assert db.ai_page(id) == (agent_at(THREAD + 1), str(html), str(handler))

    (tmp_path / 'other.html').write_text('<p>b</p>')
    other = (await tool.handler({'path': 'other.html'}))['content'][0]['text']
    assert other != f'https://t.me/test_bot?startapp={id}'

    allowed = False
    with pytest.raises(ValueError, match='Shell commands are not allowed'):
        await tool.handler({'path': 'page.html', 'on_request': 'handler'})
    with pytest.raises(ValueError, match='No file at'):
        await tool.handler({'path': 'missing.html'})


async def test_the_server_gives_the_current_file_only_to_the_owner(
    page: tuple[str, Path, Path],
):
    id, html, _ = page
    async with serving() as (url, _):
        async with aiohttp.ClientSession() as session, session.get(url) as response:
            assert (response.status, await response.read()) == (200, pages.LOADER)

        assert await post(f'{url}page', init_data(id)) == (200, PAGE)
        html.write_text('<p>edited</p>')
        assert await post(f'{url}page', init_data(id)) == (200, '<p>edited</p>')

        assert (await post(f'{url}page', None))[0] == 401
        assert (await post(f'{url}page', init_data(id, user=USER_ID + 1)))[0] == 401
        assert (await post(f'{url}page', init_data('unknown')))[0] == 404
        assert (await post(f'{url}page', init_data()))[0] == 404
        html.unlink()
        assert (await post(f'{url}page', init_data(id)))[0] == 404


async def test_the_on_request_of_a_page_runs_with_the_tools_of_the_agent_that_published_it(
    page: tuple[str, Path, Path],
):
    id, html, handler = page
    handler.write_text(
        f'#!{sys.executable}\nimport json, os\n'
        'print(json.dumps({"result": os.environ["PATH"].split(os.pathsep)[0]}))'
    )
    expected = (200, json.dumps({'result': f'/tools/{agent_at(THREAD)}'}))
    async with serving() as (url, _):
        assert await post(f'{url}request', init_data(id), 1) == expected
    response = await pages.screenshot_request(
        (agent_at(THREAD), str(html), str(handler)), agent_tools, '1'
    )
    assert (response.status, response.text) == expected


async def test_requests_run_on_request_one_at_a_time_and_notify_the_agent(
    page: tuple[str, Path, Path],
):
    id, html, _ = page
    async with serving() as (url, notified):
        answers = await asyncio.gather(
            post(f'{url}request', init_data(id), {'a': [1, '二']}),
            post(f'{url}request', init_data(id), 'b'),
        )
        results = sorted(
            (json.loads(text)['result'] for _, text in answers), key=lambda r: r['count']
        )
        assert [status for status, _ in answers] == [200, 200]
        assert [r['count'] for r in results] == [1, 2]
        assert sorted((r['request'] for r in results), key=str) == ['b', {'a': [1, '二']}]
        assert notified == [(agent_at(THREAD), 'two', pages.Source(id, str(html)))]


WAITER = '''
import json, sys
q = json.load(sys.stdin)['request']
print(json.dumps({'result': q} if q == 'answer' else {'result': 1, 'notify': 'why', 'wait': True}))
'''


async def test_a_request_with_a_wait_waits_for_its_turn_to_end(page: tuple[str, Path, Path]):
    id, html, handler = page
    handler.write_text(f'#!{sys.executable}\n{WAITER}')
    ended = asyncio.Event()
    async with serving(lambda _: ended.wait()) as (url, started):
        request = asyncio.create_task(post(f'{url}request', init_data(id), 1))
        await asyncio.sleep(0.5)
        [(thread_id, text, source)] = started
        assert (thread_id, text, source.id, source.path) == (agent_at(THREAD), 'why', id, str(html))
        assert source.wait
        assert not request.done()
        ended.set()
        assert await request == (200, '{"result": 1}')


async def test_the_first_request_of_a_turn_answers_the_request_that_waits_for_it(
    page: tuple[str, Path, Path],
):
    id, _, handler = page
    handler.write_text(f'#!{sys.executable}\n{WAITER}')
    ended = asyncio.Event()
    requested = asyncio.Event()

    async def turn(source: pages.Source):
        await source.request('answer', agent_at(THREAD), agent_tools)
        await source.request('wait', agent_at(THREAD), agent_tools)
        requested.set()
        await ended.wait()

    async with serving(turn) as (url, started):
        assert await post(f'{url}request', init_data(id), 1) == (200, '{"result": "answer"}')
        async with asyncio.timeout(5):
            await requested.wait()
        # A request of a turn starts no turn.
        assert len(started) == 1
        ended.set()


async def test_a_request_of_a_turn_fails_with_the_stderr_of_the_file(
    page: tuple[str, Path, Path],
):
    id, html, handler = page
    source = pages.Source(id, str(html))
    await source.request('a', agent_at(THREAD), agent_tools)
    handler.write_text(f'#!{sys.executable}\nimport sys\nsys.exit("boom")')
    with pytest.raises(ValueError, match='boom'):
        await source.request('a', agent_at(THREAD), agent_tools)
    db.set_ai_page('other', agent_at(THREAD), str(html), None)
    with pytest.raises(ValueError, match='takes no requests'):
        await source.request('a', agent_at(THREAD), agent_tools)


async def test_a_request_stops_waiting_for_a_long_turn_which_goes_on(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch
):
    id, _, handler = page
    handler.write_text(f'#!{sys.executable}\n{WAITER}')
    monkeypatch.setattr(pages, 'WAIT_SECS', 0.2)
    ended = asyncio.Event()
    went_on = asyncio.Event()

    async def turn(_: pages.Source):
        await ended.wait()
        went_on.set()

    async with serving(turn) as (url, _):
        assert (await post(f'{url}request', init_data(id), 1))[0] == 504
        ended.set()
        async with asyncio.timeout(1):
            await went_on.wait()


# Waits on the request `wait`, with the `notify` object of the request if any.
HOLDER = '''
import json, sys
q = json.load(sys.stdin)
if q['request'] == 'wait':
    print(json.dumps({'result': 'own', 'wait': True}))
elif isinstance(q['request'], dict):
    print(json.dumps({'result': 'own', 'wait': True, 'notify': q['request']}))
else:
    print(json.dumps({'result': [q['request'], q.get('agent')]}))
'''


@pytest.mark.usefixtures('players')
async def test_the_request_of_any_agent_answers_every_request_that_waits(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch
):
    id, html, handler = page
    handler.write_text(f'#!{sys.executable}\n{HOLDER}')
    async with serving() as (url, started):
        waits = [
            asyncio.create_task(post(f'{url}request', init_data(id), 'wait')) for _ in range(2)
        ]
        await asyncio.sleep(0.5)
        assert not any(wait.done() for wait in waits)
        assert started == []
        await pages.Source(id, str(html)).request('a', agent_at(EAST), agent_tools)
        assert await asyncio.gather(*waits) == [(200, '{"result": ["a", "east"]}')] * 2
        assert pages._waiting == {}

        monkeypatch.setattr(pages, 'WAIT_SECS', 0.2)
        assert await post(f'{url}request', init_data(id), 'wait') == (
            504,
            'No agent sent a request in time.',
        )
        assert pages._waiting == {}


@pytest.mark.usefixtures('players')
async def test_a_request_that_waits_ends_with_the_last_of_its_turns(
    page: tuple[str, Path, Path],
):
    id, _, handler = page
    handler.write_text(f'#!{sys.executable}\n{HOLDER}')
    ended = {agent_at(EAST): asyncio.Event(), agent_at(SOUTH): asyncio.Event()}
    agents = iter(ended)
    async with serving(lambda _: ended[next(agents)].wait()) as (url, started):
        request = asyncio.create_task(
            post(f'{url}request', init_data(id), {'east': 'a', 'topic-32': 'b'})
        )
        await asyncio.sleep(0.5)
        assert [source.wait for _, _, source in started] == [True, True]
        ended[agent_at(EAST)].set()
        await asyncio.sleep(0.1)
        assert not request.done()
        ended[agent_at(SOUTH)].set()
        assert await request == (200, '{"result": "own"}')


@pytest.mark.parametrize('raises', [True, False])
async def test_a_request_whose_turn_fails_answers_500(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch, raises: bool
):
    id, _, handler = page
    handler.write_text(f'#!{sys.executable}\n{WAITER}')
    monkeypatch.setattr(type(env.driver), 'on_error', on_error := MagicMock())

    async def turn(_: pages.Source) -> bool:
        if raises:
            raise RuntimeError('boom')
        # The session logged the error of the turn.
        return False

    async with serving(turn) as (url, _):
        assert await post(f'{url}request', init_data(id), 1) == (500, 'The turn failed.')
    assert on_error.call_count == raises


@pytest.mark.parametrize(
    ('script', 'reason'),
    [
        ('import sys\nprint("boom", file=sys.stderr)\nsys.exit(1)', 'exit status 1\nboom'),
        ('print("[]")', 'Invalid output'),
        ('print(\'{"data": "1"}\')', 'Invalid output'),
        ('print(\'{"notify": 1}\')', 'Invalid notify'),
        ('print(\'{"notify": "a", "wait": 1}\')', 'Invalid output'),
        ('print(\'{"notify": {"west": "a"}}\')', 'Invalid notify'),
    ],
)
async def test_a_failed_request_answers_500_and_warns_the_owner(
    page: tuple[str, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    reason: str,
):
    id, _, handler = page
    async with serving() as (url, notified):
        handler.write_text(f'#!{sys.executable}\n{script}')
        monkeypatch.setattr(pages.log, 'warning', warning := MagicMock())
        assert await post(f'{url}request', init_data(id), 1) == (500, 'The request failed.')
        assert reason in str(warning.call_args.args[2])
        assert notified == []


# Answers each request with its requester, and notifies the agents `east` and
# `topic-32`.
TABLE = '''
import json, sys
q = json.load(sys.stdin)
by = q['agent'] if 'agent' in q else q['from']
print(json.dumps({'result': by, 'notify': {'east': 'yours', 'topic-32': 'wait'}}))
'''


@pytest.mark.usefixtures('players')
async def test_a_notify_object_starts_a_turn_of_each_agent_of_its_ids(
    page: tuple[str, Path, Path],
):
    id, html, handler = page
    handler.write_text(f'#!{sys.executable}\n{TABLE}')
    source = pages.Source(id, str(html))
    async with serving() as (url, started):
        owner = {'id': USER_ID, 'name': '?', 'role': 'owner'}
        assert await post(f'{url}request', init_data(id), 1) == (
            200,
            json.dumps({'result': owner}),
        )
        assert started == [(agent_at(EAST), 'yours', source), (agent_at(SOUTH), 'wait', source)]


@pytest.mark.usefixtures('players')
async def test_a_request_of_an_agent_tells_its_id_and_notifies_the_other_agents(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch
):
    id, html, handler = page
    handler.write_text(f'#!{sys.executable}\n{TABLE}')
    monkeypatch.setattr(notify, 'WAKES', 2)
    source = pages.Source(id, str(html))
    assert await source.request(1, agent_at(EAST), agent_tools) == {agent_at(SOUTH): 'wait'}
    assert await source.request(1, agent_at(SOUTH), agent_tools) == {agent_at(EAST): 'yours'}
    with pytest.raises(ValueError, match='the 2 turns of other agents'):
        await source.request(1, agent_at(EAST), agent_tools)
    # A request of the owner lets them go on.
    async with serving() as (url, _):
        await post(f'{url}request', init_data(id), 1)
    assert await source.request(1, agent_at(EAST), agent_tools) == {agent_at(SOUTH): 'wait'}


# Answers each request with its `preview` and notifies.
NOTIFYING = '''
import json, sys
print(json.dumps({'result': json.load(sys.stdin)['preview'], 'notify': 'a'}))
'''


async def test_a_request_of_a_screenshot_tells_the_file_and_starts_no_turn(
    page: tuple[str, Path, Path], monkeypatch: pytest.MonkeyPatch
):
    id, html, handler = page
    handler.write_text(f'#!{sys.executable}\n{NOTIFYING}')
    async with serving() as (url, started):
        assert await post(f'{url}request', init_data(id), 1) == (200, '{"result": false}')
        assert len(started) == 1
        response = await pages.screenshot_request(
            (agent_at(THREAD), str(html), str(handler)), agent_tools, '1'
        )
        assert (response.status, response.text) == (200, '{"result": true}')
        assert len(started) == 1

    monkeypatch.setattr(pages.log, 'warning', warning := MagicMock())
    assert (
        await pages.screenshot_request((agent_at(THREAD), str(html), None), agent_tools, '1')
    ).status == 404
    assert (
        await pages.screenshot_request(
            (agent_at(THREAD), str(html), str(handler)), agent_tools, '{'
        )
    ).status == 400
    handler.write_text(f'#!{sys.executable}\nraise SystemExit(3)')
    assert (
        await pages.screenshot_request(
            (agent_at(THREAD), str(html), str(handler)), agent_tools, '1'
        )
    ).status == 500
    warning.assert_called_once()


async def test_the_server_refuses_the_other_requests(page: tuple[str, Path, Path], tmp_path: Path):
    id, _, _ = page
    async with serving() as (url, _):
        assert (await post(f'{url}request', None, 1))[0] == 401
        assert (await post(f'{url}request', init_data(id), raw=b'{'))[0] == 400
        assert (await post(f'{url}request', init_data(id), raw=b' ' * (pages.REQUEST_BYTES + 1)))[
            0
        ] == 413
        (plain := tmp_path / 'plain.html').write_text('<p>a</p>')
        other = db.set_ai_page('plain', agent_at(THREAD), str(plain), None)
        assert (await post(f'{url}request', init_data(other), 1))[0] == 404
        assert not (tmp_path / 'count').exists()


async def test_a_browser_opens_the_page_through_the_loader_and_sends_its_request(
    page: tuple[str, Path, Path], tmp_path: Path
):
    id, _, _ = page
    async with serving() as (url, _):
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            tab = await browser.new_page()
            await tab.goto(f'{url}#{urlencode({"tgWebAppData": init_data(id)})}')
            await tab.wait_for_function('document.getElementById("out")?.textContent === "count 1"')
            tab = await browser.new_page()
            await tab.goto(f'{url}#{urlencode({"tgWebAppData": init_data("unknown")})}')
            await tab.wait_for_function('document.body.textContent === "No such page."')
            await browser.close()
        assert (tmp_path / 'count').read_text() == '1'
