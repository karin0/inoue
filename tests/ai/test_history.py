import asyncio
import base64
import io
import json
import math
import sys

from datetime import datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_agent_sdk import create_sdk_mcp_server
from PIL import Image, ImageColor
from telegram import Dice, Message, Sticker, StickerSet
from telegram.error import BadRequest
from telegram.request import RequestData
from telegram.request._requestparameter import RequestParameter
from telethon.tl.types import InputPeerUser

from bot import PhotoPayload, StickerPayload, VoicePayload, env, message_responder
from bot.message_responder import MessageEditHandle
from bot.request import Request
from inoue.ai import chat_tools, frames, history, packs, remote, screenshot, tool_socket
from inoue.ai.agents import agent_id, agent_name, given_name, name_tool
from inoue.ai.chat_tools import SEND_TOOL, AgentKey, Ref
from inoue.ai.known import Known, _messages
from inoue.ai.mtproto import Mtproto
from inoue.ai.send import AgentSendArgs, send_tool
from inoue.db import db
from inoue.env import USER_ID
from inoue.ffmpeg import capture_ffmpeg
from inoue.text import tilde
from tests.fakes import tgs, transcript

from .conftest import agent_at, agent_tools

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from claude_agent_sdk import SdkMcpTool

BOT_ID = 7
OWNER = {'id': USER_ID, 'is_bot': False, 'first_name': 'Host'}
BOT = {'id': BOT_ID, 'is_bot': True, 'first_name': 'Bot', 'username': 'the_bot'}
NOTHING = Known({}, {}, {}, None)
SESSION = '9b2f7c4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f'
NO_PACKS = history.Packs({}, {})
STICKER = {
    'file_id': 's',
    'file_unique_id': 's',
    'width': 512,
    'height': 512,
    'is_animated': False,
    'is_video': False,
    'type': 'regular',
    'set_name': 'cats_by_bot',
    'emoji': '🥰',
}
# The pack lists the sticker of `STICKER` as its second one.
PACK = StickerSet(
    'cats_by_bot',
    'Cats',
    (Sticker('o', 'o', 512, 512, False, False, Sticker.REGULAR), Sticker.de_json(STICKER, None)),
    Sticker.REGULAR,
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setattr(chat_tools.bot.bot, 'id', BOT_ID)
    monkeypatch.setattr(chat_tools.bot.bot, 'first_name', 'Bot')
    monkeypatch.setattr(packs.bot, 'get_sticker_set', AsyncMock(return_value=PACK))
    yield
    with db.conn:
        db.conn.execute('DELETE FROM AiStickerNote;')
        db.conn.execute('DELETE FROM AiSession;')


def message(
    id: int,
    text: str | None = None,
    *,
    sender: dict[str, object] = OWNER,
    chat_id: int = USER_ID,
    thread: int | None = None,
    **extra: object,
) -> dict[str, object]:
    '''A message as the Bot API returns it.'''
    m: dict[str, object] = {
        'message_id': id,
        'date': 1_762_229_400 + id,
        'chat': {'id': chat_id, 'type': 'private'},
        'from': sender,
        **extra,
    }
    if text is not None:
        m['text'] = text
    if thread is not None:
        m |= {'message_thread_id': thread, 'is_topic_message': True}
    return m


def receive(*messages: dict[str, object]):
    for m in messages:
        history.record(Message.de_json(m, None))


async def call(payload: bytes, code: int = 200, **parameters: object) -> object:
    '''Makes a call with `parameters` that Telegram answers with `payload`.'''
    data = RequestData([RequestParameter(k, v, None) for k, v in parameters.items()])
    with patch.object(Request, 'do_request', AsyncMock(return_value=(code, payload))):
        return await Request(pool_size=1, timeout=1).post('https://api.test/x', data)


async def respond(result: object, **parameters: object):
    await call(json.dumps({'ok': True, 'result': result}).encode(), 200, **parameters)


def tools(
    thread: int = 0, known: Known = NOTHING, cwd: str = '/ai', latest: int = 100
) -> dict[str, Any]:
    '''The tools of the record of `thread`, whose session's context holds
    `known`, whose working directory is `cwd`, and whose turn answers message
    `latest`.'''

    async def read() -> Known:
        return known

    tools = cast(
        'list[SdkMcpTool[Any]]',
        history.Record(USER_ID, thread, agent_at(thread), None, agent_tools).tools(
            cwd, read, lambda: Ref(latest)
        ),
    )
    return {t.name: t for t in tools}


def test_the_server_offers_the_chat_and_the_media_tools():
    assert set(tools()) == {'chat', 'media'}


def holding(o: object) -> Known:
    '''The knowledge of a context that holds the messages that `o` describes.'''
    return Known({}, {id: (t, m, w) for id, t, m, w in _messages(o)}, {}, None)


async def read(args: dict[str, object], **kwargs: Any) -> list[dict[str, object]]:
    result = await tools(**kwargs)['chat'].handler(args)
    return json.loads(result['content'][0]['text'])


async def test_the_record_keeps_what_the_owner_and_the_bot_send_in_their_private_chat():
    receive(message(1, 'hi'))
    await respond(message(2, 'hello', sender=BOT, reply_to_message=message(1, 'hi')))
    assert await read({}) == [
        {
            'id': 1,
            'from': {'name': 'Host', 'role': 'owner'},
            'text': 'hi',
            'date': '2025-11-04 Tue 13:10',
        },
        {
            'id': 2,
            'from': {'name': 'Bot', 'role': 'bot'},
            'text': 'hello',
            'date': '2025-11-04 Tue 13:10',
            'reply_to': 1,
        },
    ]


async def test_the_record_numbers_the_messages_in_the_order_of_their_arrival():
    receive(message(10, 'hi'))
    await respond(message(11, 'hello', sender=BOT, reply_to_message=message(10, 'hi')))
    receive(message(10, 'hi again', edit_date=1_762_229_500), message(12, 'later'))
    assert [(m['id'], m['text'], m.get('reply_to')) for m in await read({})] == [
        (1, 'hi again', None),
        (2, 'hello', 1),
        (3, 'later', None),
    ]


async def test_the_record_gives_no_id_twice():
    receive(message(10, 'a'), message(11, 'b'))
    db.delete_message(USER_ID, 11)
    receive(message(12, 'c'))
    assert [m['id'] for m in await read({})] == [1, 3]


async def test_the_record_numbers_new_messages_after_the_ids_that_it_holds():
    with db.conn:
        db.conn.execute(
            'INSERT INTO Message (id, chat_id, message_id, thread_id, data) '
            'VALUES (500, ?, 500, 0, ?);',
            (USER_ID, json.dumps(message(500, 'old'))),
        )
    receive(message(501, 'new'))
    assert [m['id'] for m in await read({}, latest=1000)] == [500, 501]


@pytest.mark.parametrize(
    ('quote', 'text'),
    [
        ({'text': 'there', 'position': 3}, 'there'),
        (
            {
                'text': '',
                'position': 3,
                'is_manual': True,
                'rich_texts': [['the', {'type': 'bold', 'text': 're'}], ['and']],
            },
            'there\nand',
        ),
    ],
    ids=['plain', 'rich'],
)
async def test_an_entry_gives_the_part_of_the_message_that_it_quotes(
    quote: dict[str, object], text: str
):
    receive(
        message(1, 'hi there'),
        message(2, 'yes', reply_to_message=message(1, 'hi there'), quote=quote),
    )
    replied = (await read({}))[1]
    assert (replied['reply_to'], replied['quote']) == (1, text)


async def test_a_message_in_a_topic_replies_to_no_first_message_of_the_topic():
    root = message(1, thread=1, forum_topic_created={'name': 'New Chat', 'icon_color': 0})
    receive(root, message(2, 'hi', thread=1, reply_to_message=root))
    assert 'reply_to' not in (await read({}, thread=1))[1]


async def test_an_edit_replaces_the_recorded_message():
    receive(message(1, 'hi'))
    await respond(message(1, 'hi again', edit_date=1_762_229_500))
    assert [m['text'] for m in await read({})] == ['hi again']


async def test_the_record_keeps_every_message_of_an_album():
    await respond([message(1, sender=BOT, caption='a'), message(2, sender=BOT)])
    assert [m['id'] for m in await read({})] == [1, 2]


@pytest.mark.parametrize(
    'result',
    [
        True,
        {'message_id': 3},
        message(1, 'elsewhere', chat_id=USER_ID + 1),
    ],
)
async def test_the_record_leaves_out_other_chats_and_other_results(result: object):
    await respond(result)
    receive(message(2, 'elsewhere', chat_id=-100))
    assert db.conn.execute('SELECT COUNT(*) FROM Message;').fetchone() == (0,)


async def test_a_failed_call_raises_as_usual():
    with pytest.raises(BadRequest, match='x'):
        await call(b'{"ok": false, "error_code": 400, "description": "x"}', 400)


async def test_a_download_returns_its_bytes():
    with patch.object(Request, 'do_request', AsyncMock(return_value=(200, b'\x89PNG'))):
        assert await Request(pool_size=1, timeout=1).retrieve('https://api.test/file') == b'\x89PNG'


async def test_a_request_fails_to_initialize_before_a_driver_is_registered(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delattr(env, 'driver', raising=False)
    with pytest.raises(RuntimeError, match='register a Driver'):
        await Request(pool_size=1, timeout=1).initialize()


async def test_a_failure_to_record_a_message_raises_as_itself(monkeypatch: pytest.MonkeyPatch):
    # A network error would send the message again.
    monkeypatch.setattr('inoue.ai.record', MagicMock(side_effect=RuntimeError('disk')))
    with pytest.raises(RuntimeError, match='disk'):
        await respond(message(1, 'hi', sender=BOT))


async def test_the_chat_tool_reads_the_current_topic_before_an_id():
    receive(
        message(1, 'a', thread=10),
        message(2, 'b'),
        message(3, 'c', thread=10),
        message(4, 'd', thread=10),
    )
    assert [m['id'] for m in await read({'before_id': 4}, thread=10)] == [1, 3]
    assert [m['id'] for m in await read({'limit': 1})] == [2]


async def test_the_chat_tool_reads_up_to_the_message_that_the_turn_answers():
    receive(message(1, 'hi'), message(2, 'question'))
    await respond(message(3, '…', sender=BOT))
    receive(message(4, 'more'))
    assert [m['id'] for m in await read({}, latest=2)] == [1, 2]
    assert [m['id'] for m in await read({'before_id': 4}, latest=2)] == [1, 2]
    assert [m['id'] for m in await read({'before_id': 2}, latest=2)] == [1]


async def test_the_record_forgets_a_deleted_message(monkeypatch: pytest.MonkeyPatch):
    await respond(message(1, '…', sender=BOT))
    await respond(message(2, 'answer', sender=BOT))
    bot = MagicMock(delete_message=AsyncMock(return_value=True))
    monkeypatch.setattr(message_responder, 'bot', bot)
    assert await MessageEditHandle(USER_ID, 1).delete()
    assert [m['id'] for m in await read({})] == [2]


async def test_the_chat_tool_keeps_the_latest_messages_within_the_limit():
    receive(*(message(i, str(i)) for i in range(1, 6)))
    assert [m['id'] for m in await read({'limit': 2})] == [4, 5]


async def test_the_chat_tool_finds_a_text_or_a_caption_ignoring_case():
    receive(message(1, 'A Cat'), message(2, 'dog'), message(3, caption='cats', sender=BOT))
    assert [m['id'] for m in await read({'query': 'cat'})] == [1, 3]


async def test_the_chat_tool_reads_the_sender_of_a_message():
    receive(message(1, 'a'), message(2, 'b', sender=BOT), message(3, 'c'))
    assert [m['id'] for m in await read({'from_message_id': 3})] == [1, 3]


async def test_the_chat_tool_refers_to_a_message_that_the_context_holds():
    receive(message(1, 'a'), message(2, 'b'))
    assert (await read({}, known=Known({}, {1: ('a', None, None)}, {}, None)))[0] == {'id': 1}


async def test_the_chat_tool_reads_one_message_by_its_id_in_full_after_the_answered_one():
    receive(message(1, 'a'), message(2, 'b'), message(3, 'c'))
    known = Known({}, {3: ('c', None, None)}, {}, None)
    [m] = await read({'message_id': 3}, known=known, latest=2)
    assert (m['id'], m['text']) == (3, 'c')


@pytest.mark.parametrize(
    ('args', 'error'),
    [
        ({'message_id': 5}, 'No message 5'),
        ({'message_id': 1, 'limit': 1}, 'cannot be combined'),
    ],
)
async def test_the_chat_tool_fails_on_an_id_without_a_message_or_with_another_argument(
    args: dict[str, object], error: str
):
    receive(message(1, 'a'))
    with pytest.raises(ValueError, match=error):
        await read(args)


async def test_a_command_reads_in_full_a_message_that_the_context_holds():
    receive(message(1, 'a'))
    chat = tools(known=Known({}, {1: ('a', None, None)}, {}, None))['chat']
    server = create_sdk_mcp_server('telegram', tools=[chat])['instance']
    async with tool_socket.serving(server, lambda _line: None) as directory:
        command = await asyncio.create_subprocess_exec(
            f'{directory}/{tool_socket.COMMAND}', 'chat', '{}', stdout=asyncio.subprocess.PIPE
        )
        out, _ = await command.communicate()
    assert [m['text'] for m in json.loads(out)] == ['a']


async def test_a_message_of_another_agent_keeps_its_sender_and_folds_once_a_turn_held_it():
    receive(message(1, 'hi', sender=BOT, reply_markup=history.agent_markup(agent_at(3)).to_dict()))
    # The entry shows the id that the agent has when it is read.
    assert db.set_ai_agent(USER_ID, 3, '/ai', 'claw', None)
    [entry] = await read({})
    assert entry['from'] == {'name': 'Bot', 'role': 'bot', 'agent': 'claw'}
    assert entry['note'] == 'hi'
    assert 'text' not in entry

    assert await read({}, known=holding(entry)) == [{'id': 1}]
    assert await read({}, known=holding({**entry, 'note': 'edited'})) == [entry]


async def test_a_message_of_the_bot_carries_the_name_of_the_agent_that_wrote_it():
    assert db.set_ai_agent(USER_ID, 3, '/ai', 'claw', 'The Claw')
    assert db.set_ai_agent(USER_ID, 5, '/ai', 'paw', 'Paw\u200b')
    origin = {'type': 'user', 'date': 1, 'sender_user': BOT}
    receive(
        message(1, 'mine', sender=BOT, thread=3),
        message(
            2,
            'told',
            sender=BOT,
            thread=3,
            reply_markup=history.agent_markup(agent_at(5)).to_dict(),
        ),
        message(3, 'forwarded', sender=BOT, thread=3, forward_origin=origin),
        message(4, 'asked', thread=3),
    )
    # The button shows the name beside the id, or the id alone.
    assert history.agent_markup(agent_at(5)).inline_keyboard[0][0].text == 'Paw\u200b (paw)'
    assert history.agent_markup(agent_at(4)).inline_keyboard[0][0].text == 'topic-4'
    assert [cast('dict', e['from'])['name'] for e in await read({}, thread=3)] == [
        'The Claw',
        'Paw',
        'Bot',
        'Host',
    ]


async def test_only_an_agent_removes_its_name_and_only_the_owner_changes_its_id():
    assert db.set_ai_agent(USER_ID, 3, '/ai', 'claw', 'The Claw')
    db.add_ai_session(USER_ID, 5, 'sid', '/ai')

    async def name(agent: AgentKey, given: str) -> tuple[bool, str]:
        r = await name_tool(agent).handler({'name': given})
        return r.get('is_error', False), r['content'][0]['text']

    refused = (True, 'A name is one line of up to 64 characters.')
    assert [await name(agent_at(3), n) for n in ('a\nb', 'x' * 65)] == [refused] * 2
    assert agent_name(agent_at(3)) == 'The Claw'
    assert await name(agent_at(3), ' Paw ') == (False, 'Your name is Paw.')
    # `/name` with an id alone keeps the name.
    assert db.set_ai_agent(USER_ID, 3, '/ai', 'paw', None)
    assert (agent_id(agent_at(3)), agent_name(agent_at(3))) == ('paw', 'Paw')
    assert await name(agent_at(3), ' ') == (False, 'Your name is Bot.')
    assert (agent_id(agent_at(3)), given_name(agent_at(3))) == ('paw', None)
    assert await name(agent_at(5), 'x' * 64) == (False, f'Your name is {"x" * 64}.')
    assert (agent_id(agent_at(5)), agent_name(agent_at(5))) == ('topic-5', 'x' * 64)


@pytest.mark.parametrize(
    'extra',
    [
        {'from': OWNER},
        {
            'from': BOT,
            'forward_origin': {'type': 'user', 'date': 1, 'sender_user': OWNER},
        },
    ],
)
async def test_only_a_message_that_the_bot_sent_names_an_agent(extra: dict[str, object]):
    receive(message(1, 'hi', reply_markup=history.agent_markup(agent_at(3)).to_dict()) | extra)
    [entry] = await read({})
    assert 'agent' not in cast('dict', entry['from'])
    assert 'note' not in entry


async def test_the_chat_tool_fails_on_a_missing_message():
    with pytest.raises(ValueError, match='No message 5'):
        await read({'from_message_id': 5})


async def test_missed_keeps_the_latest_messages_of_the_topic_between_the_ids():
    receive(*(message(i, str(i), thread=10) for i in range(1, 31)), message(31, 'x'))
    missed, more = await history.Record(USER_ID, 10, agent_at(10), None, agent_tools).missed(
        Ref(5), Ref(31)
    )
    assert [m['id'] for m in missed] == list(range(31 - chat_tools.MISSED_LIMIT, 31))
    assert more
    missed, more = await history.Record(USER_ID, 10, agent_at(10), None, agent_tools).missed(
        Ref(25), Ref(31)
    )
    assert [m['id'] for m in missed] == list(range(26, 31))
    assert not more


GROUP = -1005


def in_group(
    id: int,
    text: str | None = None,
    *,
    thread: int,
    sender: dict[str, object] = OWNER,
    **extra: object,
) -> dict[str, object]:
    '''A message of the topic `thread` of the supergroup `GROUP`.'''
    chat = {'id': GROUP, 'type': 'supergroup', 'title': 'G', 'is_forum': True}
    return message(id, text, sender=sender, thread=thread) | extra | {'chat': chat}


async def test_the_record_keeps_nothing_of_an_unrecorded_command_of_the_private_chat():
    assert db.join_ai_channel(GROUP, 20, agent_at(10)) == (1, True)
    turns: list[asyncio.Task[None]] = []

    @history.unrecorded
    async def handle(_: object, msg: Message, answer: dict[str, object]) -> str:
        await respond(answer)
        # A task that the command starts, such as a turn, records its messages.
        turns.append(asyncio.create_task(respond(message(9, 'turn', sender=BOT))))
        await turns[-1]
        return 'done'

    receive(message(1, 'a'), command := message(2, '/rewind'))
    answer = message(3, 'answer', sender=BOT)
    assert await handle(MagicMock(), Message.de_json(command, None), answer) == 'done'
    await respond(message(10, 'later', sender=BOT))
    assert [m['text'] for m in await read({})] == ['a', 'turn', 'later']
    # Each bot keeps a record of a channel, which would differ from the others.
    receive(command := in_group(1, '/rewind', thread=20))
    answer = in_group(2, 'answer', thread=20, sender=BOT)
    await handle(MagicMock(), Message.de_json(command, None), answer)
    listed = await read({}, thread=10)
    assert [m['text'] for m in listed if 'channel' in m] == ['/rewind', 'answer']


async def test_the_record_of_an_agent_reads_its_channels_with_their_ids():
    assert db.join_ai_channel(GROUP, 20, agent_at(10)) == (1, True)
    assert db.join_ai_channel(GROUP, 30, agent_at(11)) == (2, True)
    receive(
        message(1, 'a', thread=10),
        in_group(1, 'b', thread=20),
        in_group(2, 'c', thread=30),
        message(2, 'd', thread=10),
        in_group(3, 'e', thread=20),
        # The record keeps no other topic of the group, and no service message
        # of a channel.
        in_group(4, 'f', thread=40),
        in_group(5, thread=20, new_chat_members=[BOT]),
    )
    missed, _ = await history.Record(USER_ID, 10, agent_at(10), None, agent_tools).missed(
        Ref(1), Ref(5)
    )
    assert [(m['id'], m.get('channel')) for m in missed] == [(2, '#1'), (4, None)]
    listed = await read({}, thread=10)
    assert [(m['id'], m.get('channel')) for m in listed] == [
        (1, None),
        (2, '#1'),
        (4, None),
        (5, '#1'),
    ]
    assert [m['id'] for m in await read({'query': 'b'}, thread=10)] == [2]
    # The agent reads a channel of another agent only through its tools.
    with pytest.raises(ValueError, match=r'No message 3\.'):
        await read({'message_id': 3}, thread=10)
    [one] = await read({'message_id': 3}, thread=11)
    assert one['channel'] == '#2'
    assert db.conn.execute('SELECT COUNT(*) FROM Message;').fetchone() == (5,)


@pytest.mark.parametrize(
    ('data', 'text', 'person'),
    [
        ('agent_4_a', 'Ann (a)', {'name': 'Ann', 'agent': 'a@other_bot'}),
        # A name that is no name falls back to the name of the bot.
        ('agent_4_a', f'{"n" * 65} (a)', {'name': 'Other', 'agent': 'a@other_bot'}),
        ('agent_4_a', 'a', {'name': 'Other', 'agent': 'a@other_bot'}),
        ('agent_4', 'a', None),
        ('other', 'a', None),
    ],
)
async def test_a_message_of_another_bot_in_a_channel_names_the_agent_of_its_button(
    monkeypatch: pytest.MonkeyPatch, data: str, text: str, person: dict[str, str] | None
):
    monkeypatch.setitem(remote.bots, 99, remote.Bot(99, 'other_bot', 'Other'))
    db.join_ai_channel(GROUP, 20, agent_at(10))
    other = {'id': 99, 'is_bot': True, 'first_name': 'Other', 'username': 'other_bot'}
    button = {'text': text, 'callback_data': data}
    receive(
        in_group(1, 'hi', thread=20, sender=other, reply_markup={'inline_keyboard': [[button]]})
    )
    [entry] = await read({}, thread=10)
    if person is None:
        assert (entry['from'], entry['text']) == ({'name': 'Other', 'username': 'other_bot'}, 'hi')
    else:
        assert (entry['from'], entry['note']) == (person, 'hi')


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    '''The bytes of each file id that the Bot API downloads.'''
    data: dict[str, bytes] = {}

    async def get_file(file_id: str) -> MagicMock:
        return MagicMock(
            file_path=f'photos/{file_id}.jpg',
            download_as_bytearray=AsyncMock(return_value=bytearray(data[file_id])),
            download_to_drive=AsyncMock(side_effect=lambda path: path),
        )

    monkeypatch.setattr(history.bot, 'get_file', get_file)
    return data


def photo(file_id: str, size: int) -> dict[str, object]:
    return {
        'file_id': file_id,
        'file_unique_id': file_id,
        'width': 1,
        'height': 1,
        'file_size': size,
    }


def picture(size: tuple[int, int], mode: str = 'RGB', format: str = 'JPEG') -> bytes:
    out = io.BytesIO()
    Image.new(mode, size).save(out, format)
    return out.getvalue()


async def test_the_media_tool_shows_the_largest_photo(files: dict[str, bytes]):
    files['big'] = picture((2000, 1000))
    receive(message(1, photo=[photo('small', 1), photo('big', 4)]))
    assert await tools()['media'].handler({'message_id': 1}) == {
        'content': [
            {
                'type': 'image',
                'data': base64.b64encode(files['big']).decode(),
                'mimeType': 'image/jpeg',
            }
        ]
    }


@pytest.mark.parametrize(
    ('mode', 'format', 'mime'), [('RGB', 'WEBP', 'image/jpeg'), ('RGBA', 'PNG', 'image/png')]
)
async def test_the_media_tool_shrinks_an_image_to_the_side_that_the_api_takes(
    files: dict[str, bytes], mode: str, format: str, mime: str
):
    files['big'] = picture((3000, 1500), mode, format)
    document = {'file_id': 'big', 'file_unique_id': 'big', 'mime_type': 'image/webp'}
    receive(message(1, document=document))
    shown = (await tools()['media'].handler({'message_id': 1}))['content'][0]
    assert shown['mimeType'] == mime
    with Image.open(io.BytesIO(base64.b64decode(shown['data']))) as im:
        assert im.size == (chat_tools.IMAGE_SIDE, chat_tools.IMAGE_SIDE // 2)


async def test_the_media_tool_fails_on_an_image_that_it_cannot_read(files: dict[str, bytes]):
    files['p'] = b'jpeg'
    receive(message(1, photo=[photo('p', 4)]))
    assert await tools()['media'].handler({'message_id': 1}) == {
        'content': [{'type': 'text', 'text': 'The image/jpeg file is not an image.'}],
        'is_error': True,
    }


async def test_the_media_tool_shows_the_thumbnail_of_a_large_video(files: dict[str, bytes]):
    files['thumb'] = b'RIFF\0\0\0\0WEBP'
    video = {
        'file_id': 'video',
        'file_unique_id': 'video',
        'width': 1,
        'height': 1,
        'duration': 1,
        'mime_type': 'video/mp4',
        'file_size': 1 << 30,
        'thumbnail': photo('thumb', 12),
    }
    receive(message(1, video=video))
    content = (await tools()['media'].handler({'message_id': 1}))['content']
    assert content[0] == {'type': 'text', 'text': 'The thumbnail of this video.'}
    assert content[1]['mimeType'] == 'image/webp'


async def test_the_media_tool_fails_on_a_message_without_media():
    receive(message(1, 'a'))
    assert (await tools()['media'].handler({'message_id': 1}))['is_error']


async def test_the_media_tool_saves_the_file_beside_what_it_shows(
    monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes], tmp_path: Path
):
    monkeypatch.setenv('HOME', str(tmp_path))
    files['p'] = picture((1, 1))
    receive(message(1, photo=[photo('p', 4)]))
    content = (await tools(cwd=str(tmp_path))['media'].handler({'message_id': 1, 'save': True}))[
        'content'
    ]
    assert content[0] == {'type': 'text', 'text': f'Saved at ~/media/{USER_ID}_1.jpg.'}
    assert content[1]['type'] == 'image'


async def test_the_media_tool_shows_and_saves_a_screenshot_of_a_widget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    times: list[str | None] = []

    async def shoot(html: str, data: str | None, time: str | None) -> bytes:
        times.append(time)
        return await screenshot.screenshot(html, data, time)

    monkeypatch.setattr(history, 'screenshot', shoot)
    html = '<script>document.documentElement.style.background = TelegramWidget.chatData</script>'
    m = message(1, sender=BOT, widget={'html': html, 'chat_data': '#ff0000'})
    receive(m)
    media = tools(cwd=str(tmp_path))['media']
    content = (await media.handler({'message_id': 1, 'save': True}))['content']
    saved = tmp_path / 'media' / f'{USER_ID}_1.png'
    assert content[:2] == [
        {'type': 'text', 'text': f'Saved at {tilde(str(saved))}.'},
        {'type': 'text', 'text': screenshot.SCREENSHOT},
    ]
    png = base64.b64decode(content[2]['data'])
    assert saved.read_bytes() == png
    with Image.open(io.BytesIO(png)) as im:
        assert im.convert('RGB').getpixel((0, 0)) == (255, 0, 0)
    assert (await media.handler({'message_id': 1, 'frames': 2}))['is_error']
    # The app shows the time of the message in the owner's zone, and in the
    # line of a caption below the widget.
    receive(message(2, sender=BOT, widget={'html': html}, caption='c'))
    await media.handler({'message_id': 2})
    assert times == [f'{datetime.fromtimestamp(cast("int", m["date"])):%H:%M}', None]


# Paints the result of a request that it sends as it loads, or red when the
# request fails.
REQUESTING = '''<body><script>
fetch('request', { method: 'POST', body: '1' })
  .then((r) => (r.ok ? r.json() : { result: '#ff0000' }))
  .then(({ result }) => { document.body.style.background = result; });
</script>'''


async def test_the_media_tool_shows_a_screenshot_of_the_page_that_a_message_links(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(chat_tools.bot.bot, 'username', 'the_bot')
    file = tmp_path / 'page.html'
    file.write_text('<body style="background: #ff0000">')
    link = f'https://t.me/the_bot?startapp={db.set_ai_page("shown", agent_at(0), str(file), None)}'
    receive(message(1, link, sender=BOT, entities=[link_entity(0, len(link))]))
    media = tools(cwd=str(tmp_path))['media']
    content = (await media.handler({'message_id': 1}))['content']
    assert content[0] == {'type': 'text', 'text': screenshot.PAGE_SCREENSHOT}
    with Image.open(io.BytesIO(base64.b64decode(content[1]['data']))) as im:
        assert im.convert('RGB').getpixel((0, 0)) == (255, 0, 0)
    assert (await media.handler({'message_id': 1, 'frames': 2}))['is_error']
    file.unlink()
    assert (await media.handler({'message_id': 1}))['is_error']


async def test_a_screenshot_of_a_page_runs_its_on_request_only_for_its_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(chat_tools.bot.bot, 'username', 'the_bot')
    (file := tmp_path / 'page.html').write_text(REQUESTING)
    (handler := tmp_path / 'handler').write_text(
        f'#!{sys.executable}\nprint(\'{{"result": "#00ff00", "notify": "n"}}\')'
    )
    handler.chmod(0o755)
    page = db.set_ai_page('asking', agent_at(0), str(file), str(handler))
    link = f'https://t.me/the_bot?startapp={page}'

    for thread, text, color in (
        (0, screenshot.PAGE_SCREENSHOT, (0, 255, 0)),
        (7, screenshot.PAGE_SCREENSHOT + screenshot.REFUSED, (255, 0, 0)),
    ):
        content = (await tools(thread, cwd=str(tmp_path))['media'].handler({'link': link}))[
            'content'
        ]
        assert content[0] == {'type': 'text', 'text': text}
        with Image.open(io.BytesIO(base64.b64decode(content[1]['data']))) as im:
            assert im.convert('RGB').getpixel((0, 0)) == color


COLORS = ('red', 'lime', 'blue', 'white')


async def encode(*args: str) -> bytes:
    return await capture_ffmpeg(*args, 'pipe:1')


def colors(*names: str) -> tuple[str, ...]:
    '''The ffmpeg arguments of a video at 10 frames per second that shows each
    color of `names` for a second.'''
    sources = [f'color={c}:s=32x32:d=1:r=10' for c in names]
    return (
        *(arg for source in sources for arg in ('-f', 'lavfi', '-i', source)),
        '-filter_complex',
        f'concat=n={len(names)}',
    )


def animation(file_id: str, mime: str, size: int = 1) -> dict[str, object]:
    return {
        'file_id': file_id,
        'file_unique_id': file_id,
        'width': 32,
        'height': 32,
        'duration': 4,
        'mime_type': mime,
        'file_size': size,
    }


def video_sticker(file_id: str, *, animated: bool = False) -> dict[str, object]:
    return {
        'file_id': file_id,
        'file_unique_id': file_id,
        'width': 32,
        'height': 32,
        'is_animated': animated,
        'is_video': not animated,
        'type': 'regular',
    }


def grid_of(content: list[dict[str, Any]]) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(content[1]['data'])))


def cells(im: Image.Image, count: int) -> list[tuple[int, ...]]:
    '''The color at the center of each of the first `count` cells of the grid.'''
    columns = math.ceil(math.sqrt(count))
    side = im.width // columns
    return [
        cast(
            'tuple[int, ...]',
            im.getpixel((side * (i % columns) + side // 2, side * (i // columns) + side // 2)),
        )
        for i in range(count)
    ]


def nearest(color: tuple[int, ...]) -> str:
    '''The name of the color of `COLORS` or black that lies nearest `color`.'''

    def distance(name: str) -> int:
        return sum((a - b) ** 2 for a, b in zip(color, ImageColor.getrgb(name), strict=True))

    return min((*COLORS, 'black'), key=distance)


@pytest.mark.parametrize('start', [0, 5])
async def test_the_media_tool_shows_frames_evenly_spaced_over_a_video(
    files: dict[str, bytes], start: int
):
    files['v'] = await encode(*colors(*COLORS), '-output_ts_offset', str(start), '-f', 'matroska')
    receive(message(1, animation=animation('v', 'video/mp4')))
    content = (await tools()['media'].handler({'message_id': 1, 'frames': 4}))['content']
    assert content[0] == {
        'type': 'text',
        'text': 'Frames of this animation of 4.00 s, row by row, at 0.49, 1.46, 2.44, 3.41 s.',
    }
    im = grid_of(content)
    assert im.size == (frames.GRID_SIDE, frames.GRID_SIDE)
    assert list(map(nearest, cells(im, 4))) == list(COLORS)


async def test_the_media_tool_shows_the_transparency_of_a_video_sticker_on_white(
    files: dict[str, bytes],
):
    files['s'] = await encode(
        '-f',
        'lavfi',
        '-i',
        'color=red@0:s=32x32:d=1:r=10,format=yuva420p',
        '-c:v',
        'libvpx-vp9',
        '-pix_fmt',
        'yuva420p',
        '-auto-alt-ref',
        '0',
        '-f',
        'webm',
    )
    receive(message(1, sticker=video_sticker('s')))
    content = (await tools()['media'].handler({'message_id': 1, 'frames': 1}))['content']
    assert nearest(cells(grid_of(content), 1)[0]) == 'white'


async def test_the_media_tool_repeats_the_only_frame_of_a_still_animation(
    files: dict[str, bytes],
):
    files['g'] = await encode('-f', 'lavfi', '-i', 'color=blue:s=32x32:d=0.1:r=10', '-f', 'gif')
    receive(message(1, animation=animation('g', 'image/gif')))
    content = (await tools()['media'].handler({'message_id': 1, 'frames': 4}))['content']
    assert content[0]['text'].endswith('at 0.00, 0.00, 0.00, 0.00 s.')
    assert set(map(nearest, cells(grid_of(content), 4))) == {'blue'}


async def test_the_media_tool_shows_frames_evenly_spaced_over_an_animated_sticker(
    files: dict[str, bytes],
):
    files['t'] = tgs(*COLORS)
    receive(message(1, sticker=video_sticker('t', animated=True)))
    content = (await tools()['media'].handler({'message_id': 1, 'frames': 4}))['content']
    assert content[0] == {
        'type': 'text',
        'text': 'Frames of this sticker of 4.00 s, row by row, at 0.50, 1.50, 2.40, 3.40 s.',
    }
    assert list(map(nearest, cells(grid_of(content), 4))) == list(COLORS)


async def test_the_media_tool_fails_once_the_frames_take_too_long(
    monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]
):
    files['v'] = b'video'

    async def probe(path: str) -> tuple[str, float, float]:
        await asyncio.sleep(1)
        raise AssertionError(path)

    monkeypatch.setattr(frames, '_probe', probe)
    monkeypatch.setattr(frames, 'FRAMES_TIMEOUT', 0.01)
    receive(message(1, animation=animation('v', 'video/mp4')))
    with pytest.raises(RuntimeError, match=r'Extracting the frames took over 0\.01 s\.'):
        await tools()['media'].handler({'message_id': 1, 'frames': 4})


@pytest.mark.parametrize(
    ('m', 'count', 'text'),
    [
        (message(1, photo=[photo('p', 4)]), 4, 'The photo of type image/jpeg has no frames.'),
        (message(1, animation=animation('v', 'video/mp4')), 0, '`frames` must be from 1 to 16.'),
        (message(1, animation=animation('v', 'video/mp4')), 17, '`frames` must be from 1 to 16.'),
        (
            message(1, animation=animation('v', 'video/mp4', frames.FRAMES_LIMIT + 1)),
            4,
            (
                f'The animation has {frames.FRAMES_LIMIT + 1} bytes, over the limit of '
                f'{frames.FRAMES_LIMIT}.'
            ),
        ),
    ],
)
async def test_the_media_tool_refuses_frames_that_it_cannot_show(
    m: dict[str, object], count: int, text: str
):
    receive(m)
    assert await tools()['media'].handler({'message_id': 1, 'frames': count}) == {
        'content': [{'type': 'text', 'text': text}],
        'is_error': True,
    }


LOCATION = {'latitude': 35.7, 'longitude': 139.7}


@pytest.mark.parametrize(
    ('extra', 'shown'),
    [
        ({'dice': {'emoji': '🎲', 'value': 6}}, {'dice': {'emoji': '🎲', 'value': 6}}),
        (
            {
                'location': LOCATION,
                'venue': {'location': LOCATION, 'title': 'Ca\u200bfe', 'address': 'Ueno'},
            },
            {
                'location': LOCATION,
                'venue': {'location': LOCATION, 'title': 'Cafe', 'address': 'Ueno'},
            },
        ),
        ({'new_chat_title': 'Ne\u200bw'}, {'new_chat_title': 'New'}),
        # PTB keeps the fields that it does not know in `api_kwargs`.
        (
            {'rich_message': {'blocks': [{'type': 'paragraph', 'text': 'H\u200bi'}]}},
            {'rich': {'blocks': [{'type': 'paragraph', 'text': 'Hi'}]}},
        ),
        (
            {'widget': {'html': '<b>Usage</b>', 'chat_data': '{"context":1\u200b2}'}},
            {'widget': {'data': '{"context":12}'}},
        ),
        ({'widget': {'html': '<b>Usage</b>'}}, {'widget': {}}),
    ],
)
def test_an_entry_shows_the_other_content_as_the_bot_api_sends_it(
    extra: dict[str, object], shown: dict[str, object]
):
    receive(m := message(3) | extra)
    fields = history.describe(Message.de_json(m, None), '', NO_PACKS)
    del fields['from']
    assert fields == {'id': 1, **shown}


def test_a_message_outside_the_record_has_no_id():
    fields = history.describe(Message.de_json(message(3, 'hi'), None), 'hi', NO_PACKS)
    assert 'id' not in fields
    other = history.describe(Message.de_json(message(3, 'hi', chat_id=-5), None), 'hi', NO_PACKS)
    assert other['id'] == 3


@pytest.mark.parametrize(
    ('extra', 'peer'),
    [
        ({}, (USER_ID, None)),
        (
            {
                'forward_origin': {
                    'type': 'user',
                    'date': 1,
                    'sender_user': {'id': 11, 'is_bot': False, 'first_name': 'B', 'username': 'b'},
                }
            },
            (11, 'b'),
        ),
        (
            {
                'forward_origin': {
                    'type': 'channel',
                    'date': 1,
                    'chat': {'id': -1003, 'type': 'channel', 'title': 'C'},
                    'message_id': 4,
                }
            },
            (-1003, None),
        ),
    ],
)
async def test_the_profile_tool_resolves_the_author_over_mtproto(
    monkeypatch: pytest.MonkeyPatch, extra: dict[str, object], peer: tuple[int, str | None]
):
    receive(message(3, 'hi') | extra)
    reader = object.__new__(Mtproto)
    reader.client = MagicMock(
        side_effect=AsyncMock(return_value=EMPTY_PROFILE),
        download_profile_photo=AsyncMock(return_value=None),
    )
    entity = AsyncMock(return_value=InputPeerUser(11, 0))
    monkeypatch.setattr(Mtproto, 'entity', entity)
    server = history.Record(USER_ID, 0, agent_at(0), reader, agent_tools).tools(
        '/ai', AsyncMock(), lambda: Ref(1)
    )
    profile = {t.name: t for t in cast('list[SdkMcpTool[Any]]', server)}['profile']
    await profile.handler({'message_id': 1})
    entity.assert_awaited_once_with(*peer)


EMPTY_PROFILE = MagicMock(
    full_user=MagicMock(about=None, birthday=None, personal_channel_id=None),
    full_chat=MagicMock(about=None),
)


async def test_the_profile_tool_fails_on_a_forward_from_a_hidden_author():
    origin = {'type': 'hidden_user', 'date': 1, 'sender_user_name': 'B'}
    receive(message(3, 'hi', forward_origin=origin))
    reader = object.__new__(Mtproto)
    server = history.Record(USER_ID, 0, agent_at(0), reader, agent_tools).tools(
        '/ai', AsyncMock(), lambda: Ref(1)
    )
    profile = {t.name: t for t in cast('list[SdkMcpTool[Any]]', server)}['profile']
    with pytest.raises(ValueError, match='message 1 is hidden'):
        await profile.handler({'message_id': 1})


RICH = {'blocks': [{'type': 'paragraph', 'text': ['A ', {'type': 'bold', 'text': 'Cat'}]}]}


@pytest.mark.parametrize('source', ['markdown', 'html'])
async def test_the_history_keeps_a_rich_message_as_the_bot_wrote_it(source: str):
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={source: 'A **Cat**'})
    assert [e.get('rich') for e in await read({})] == [{source: 'A **Cat**'}]


async def test_an_edit_replaces_the_source_of_a_rich_message():
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={'markdown': 'a'})
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={'markdown': 'b'})
    assert [e.get('rich') for e in await read({})] == [{'markdown': 'b'}]


async def test_an_edit_of_the_buttons_keeps_the_source_of_a_rich_message():
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={'markdown': 'a'})
    await respond(message(2, sender=BOT, rich_message=RICH), reply_markup={'inline_keyboard': []})
    assert [e.get('rich') for e in await read({})] == [{'markdown': 'a'}]


async def test_the_record_keeps_the_blocks_that_telegram_returned():
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={'blocks': []})
    assert [e.get('rich') for e in await read({})] == [RICH]


async def test_a_rich_message_without_its_source_reads_as_its_blocks():
    receive(message(2, rich_message=RICH))
    assert [e.get('rich') for e in await read({})] == [RICH]


async def test_a_copy_of_a_rich_message_reads_as_the_bot_wrote_it():
    await respond(message(2, sender=BOT, rich_message=RICH), rich_message={'markdown': 'A **Cat**'})
    copy = Message.de_json(message(2, sender=BOT, rich_message=RICH), None)
    assert history.describe(copy, '', NO_PACKS)['rich'] == {'markdown': 'A **Cat**'}


async def test_the_chat_tool_finds_the_text_of_a_rich_message_across_its_formatting():
    receive(message(1, 'dog'), message(2, rich_message=RICH))
    assert [m['id'] for m in await read({'query': 'a cat'})] == [2]
    assert await read({'query': 'bold'}) == []


async def test_the_history_refers_to_media_that_the_send_tool_sent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    await respond(m := message(2, sender=BOT, sticker=STICKER))
    (tmp_path / 'a.webp').write_bytes(b'webp')
    deliver = AsyncMock(return_value=Message.de_json(m, None))
    tool = send_tool(
        str(tmp_path),
        USER_ID,
        None,
        lambda: False,
        deliver=deliver,
        dice=AsyncMock(),
        agent=None,
        known=AsyncMock(),
    )
    args: AgentSendArgs = {'path': 'a.webp'}
    result = await tool.handler(args)
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    use = {'type': 'tool_use', 'id': 's', 'name': SEND_TOOL, 'input': args}
    done = {'type': 'tool_result', 'tool_use_id': 's', 'content': result['content']}
    transcript(tmp_path, str(tmp_path), SESSION, ('assistant', [use]), ('user', [done]))
    assert await read({}, known=Known.read(SESSION, str(tmp_path))) == [{'id': 1}]


async def test_an_entry_shows_a_sticker_by_its_number_in_its_pack_with_its_note():
    db.set_ai_sticker_note('s', 'cats_by_bot', agent_at(0), 1794199560, 'a cat')
    receive(message(1, sticker=STICKER))
    (entry,) = await read({})
    assert entry['media'] == {
        'kind': 'sticker',
        'mime': 'image/webp',
        'emoji': '🥰',
        'sticker': 'cats_by_bot/1',
        'noted_at': '2026-11-09 Mon 13:46',
        'note': 'a cat',
    }


async def test_an_entry_shows_an_agent_only_its_own_note_on_a_sticker():
    db.set_ai_sticker_note('s', 'cats_by_bot', None, 1794199560, 'a cat')
    db.set_ai_sticker_note('s', 'cats_by_bot', agent_at(5), 1794199560, 'their cat')
    receive(message(1, sticker=STICKER) | {'message_thread_id': 3, 'is_topic_message': True})
    sticker = {'kind': 'sticker', 'mime': 'image/webp', 'emoji': '🥰', 'sticker': 'cats_by_bot/1'}

    async def media() -> object:
        result = await tools(3)['chat'].handler({})
        return json.loads(result['content'][0]['text'])[0]['media']

    assert await media() == sticker
    db.set_ai_sticker_note('s', 'cats_by_bot', agent_at(3), 1794199560, 'my cat')
    assert await media() == {**sticker, 'noted_at': '2026-11-09 Mon 13:46', 'note': 'my cat'}


@pytest.mark.parametrize(
    'get',
    [
        AsyncMock(side_effect=BadRequest('Stickerset_invalid')),
        AsyncMock(return_value=StickerSet('cats_by_bot', 'Cats', (), Sticker.REGULAR)),
    ],
)
async def test_an_entry_shows_only_the_pack_of_a_sticker_that_the_pack_lacks(
    monkeypatch: pytest.MonkeyPatch, get: AsyncMock
):
    monkeypatch.setattr(packs.bot, 'get_sticker_set', get)
    receive(message(1, sticker=STICKER))
    (entry,) = await read({})
    assert entry['media'] == {
        'kind': 'sticker',
        'mime': 'image/webp',
        'emoji': '🥰',
        'pack': 'cats_by_bot',
    }


@pytest.mark.parametrize(
    ('extra', 'shown'),
    [
        (
            {'voice': {'file_id': 'v', 'file_unique_id': 'v', 'duration': 7}},
            {'kind': 'voice', 'seconds': 7},
        ),
        (
            {
                'video': {
                    'file_id': 'v',
                    'file_unique_id': 'v',
                    'width': 1,
                    'height': 1,
                    'duration': 90,
                }
            },
            {'kind': 'video', 'seconds': 90},
        ),
    ],
)
async def test_an_entry_shows_the_duration_of_a_voice_message_or_a_video(
    extra: dict[str, object], shown: dict[str, object]
):
    receive(message(1) | extra)
    (entry,) = await read({})
    assert entry['media'] == shown


@pytest.mark.parametrize(
    ('extra', 'kind', 'file_id'),
    [
        ({'photo': [photo('small', 1), photo('big', 4)]}, PhotoPayload, 'big'),
        ({'voice': {'file_id': 'v', 'file_unique_id': 'v', 'duration': 1}}, VoicePayload, 'v'),
    ],
)
async def test_the_media_of_a_message_is_sent_again_by_its_file_id(
    extra: dict[str, object], kind: type, file_id: str
):
    receive(message(1) | extra)
    media = await history.Record(USER_ID, 0, agent_at(0), None, agent_tools).payload(Ref(1))
    assert type(media) is kind
    assert not isinstance(media, Dice)
    assert media.content == file_id


async def test_a_sticker_is_sent_again_with_its_pack_and_its_unique_id():
    receive(message(1) | {'sticker': STICKER | {'set_name': 'cats_by_bot'}})
    media = await history.Record(USER_ID, 0, agent_at(0), None, agent_tools).payload(Ref(1))
    assert isinstance(media, StickerPayload)
    assert isinstance(s := media.content, Sticker)
    assert (s.file_id, s.file_unique_id, s.set_name) == ('s', 's', 'cats_by_bot')


async def test_the_dice_of_a_message_is_rolled_again():
    receive(message(1) | {'dice': {'emoji': '🎯', 'value': 6}})
    assert await history.Record(USER_ID, 0, agent_at(0), None, agent_tools).payload(Ref(1)) == Dice(
        6, '🎯'
    )


async def test_only_media_that_the_bot_api_sends_by_its_file_id_is_sent_again():
    animation = {'file_id': 'a', 'file_unique_id': 'a', 'width': 1, 'height': 1, 'duration': 1}
    receive(message(1, 'a'), message(2, animation=animation, document=animation))
    record = history.Record(USER_ID, 0, agent_at(0), None, agent_tools)
    with pytest.raises(ValueError, match='Message 1 has no media'):
        await record.payload(Ref(1))
    with pytest.raises(ValueError, match='animation of message 2 cannot be sent'):
        await record.payload(Ref(2))


def link_entity(offset: int, length: int, **extra: object) -> dict[str, object]:
    return {'type': 'url', 'offset': offset, 'length': length, **extra}


@pytest.mark.parametrize(
    ('extra', 'url'),
    [
        ({'entities': [link_entity(0, 15), link_entity(16, 15)]}, 'https://a.co/xy'),
        (
            {
                'entities': [link_entity(0, 15), link_entity(16, 15)],
                'link_preview_options': {'url': 'https://b.co/zw'},
            },
            'https://b.co/zw',
        ),
        (
            {'entities': [link_entity(0, 3, type='text_link', url='https://c.co')]},
            'https://c.co',
        ),
        ({}, None),
    ],
)
def test_the_link_of_a_message_is_the_one_that_telegram_previews(
    extra: dict[str, object], url: str | None
):
    m = Message.de_json(message(3, 'https://a.co/xy https://b.co/zw') | extra, None)
    assert history.link(m) == url


async def test_the_media_tool_shows_the_media_of_the_link_preview_of_a_text(
    monkeypatch: pytest.MonkeyPatch,
):
    receive(message(3, 'https://a.co/xy', entities=[link_entity(0, 15)]))
    shown = {'content': []}
    page_media = AsyncMock(return_value=shown)
    monkeypatch.setattr(Mtproto, 'page_media', page_media)
    reader = object.__new__(Mtproto)
    server = history.Record(USER_ID, 0, agent_at(0), reader, agent_tools).tools(
        '/ai', AsyncMock(), lambda: Ref(1)
    )
    media = {t.name: t for t in cast('list[SdkMcpTool[Any]]', server)}['media']
    assert await media.handler({'message_id': 1, 'frames': 2}) is shown
    page_media.assert_awaited_once_with('https://a.co/xy', 2, None)


async def test_the_media_tool_takes_a_link_in_place_of_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(chat_tools.bot.bot, 'username', 'the_bot')
    file = tmp_path / 'page.html'
    file.write_text('<body style="background: #ff0000">')
    link = f'https://t.me/the_bot?startapp={db.set_ai_page("linked", agent_at(0), str(file), None)}'
    page_media = AsyncMock(return_value=(shown := {'content': []}))
    monkeypatch.setattr(Mtproto, 'page_media', page_media)
    reader = object.__new__(Mtproto)
    server = history.Record(USER_ID, 0, agent_at(0), reader, agent_tools).tools(
        str(tmp_path), AsyncMock(), lambda: Ref(3)
    )
    media = {t.name: t for t in cast('list[SdkMcpTool[Any]]', server)}['media']

    content = (await media.handler({'link': link, 'save': True}))['content']
    assert content[1] == {'type': 'text', 'text': screenshot.PAGE_SCREENSHOT}
    [saved] = (tmp_path / 'media').iterdir()
    with Image.open(saved) as im:
        assert im.convert('RGB').getpixel((0, 0)) == (255, 0, 0)
    page_media.assert_not_awaited()

    assert await media.handler({'link': 'https://a.co/xy', 'frames': 2}) is shown
    page_media.assert_awaited_once_with('https://a.co/xy', 2, None)
    for args in ({}, {'frames': 2}, {'message_id': 3, 'link': link}):
        result = await media.handler(args)
        assert result['content'][0]['text'] == 'Give one of `message_id` and `link`.'

    plain = tools(cwd=str(tmp_path))['media']
    result = await plain.handler({'link': 'https://a.co/xy'})
    assert result['content'][0]['text'] == 'The preview of the link has no media.'


async def test_the_media_tool_fails_on_a_text_without_a_link():
    receive(message(3, 'hi'))
    reader = object.__new__(Mtproto)
    server = history.Record(USER_ID, 0, agent_at(0), reader, agent_tools).tools(
        '/ai', AsyncMock(), lambda: Ref(1)
    )
    media = {t.name: t for t in cast('list[SdkMcpTool[Any]]', server)}['media']
    assert await media.handler({'message_id': 1}) == {
        'content': [{'type': 'text', 'text': 'The message has no media.'}],
        'is_error': True,
    }


def test_an_agent_reaches_by_id_its_topic_its_channels_and_its_own_texts(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(history.bot.bot, 'id', 7)
    db.add_ai_session(USER_ID, 3, 'three', '/ai')
    db.add_ai_session(USER_ID, 5, 'five', '/ai')
    db.join_ai_channel(-100, 0, agent_at(3))
    bot = {'id': 7, 'is_bot': True, 'first_name': 'Bot'}
    owner = {'id': USER_ID, 'is_bot': False, 'first_name': 'Host'}

    def at(thread: int | None, sender: dict, **fields: object) -> Message:
        chat = (
            {'id': USER_ID, 'type': 'private'}
            if thread is not None
            else {
                'id': -100,
                'type': 'supergroup',
            }
        )
        topic = {} if thread is None else {'message_thread_id': thread, 'is_topic_message': True}
        data = {'message_id': 1, 'date': 0, 'chat': chat, 'from': sender, 'text': 'x', **topic}
        return Message.de_json(data | fields, None)

    signed = history.agent_markup(agent_at(3)).to_dict()
    assert history.sees(agent_at(3), at(3, owner))
    assert history.sees(agent_at(3), at(None, owner))
    assert history.sees(agent_at(3), at(5, bot, reply_markup=signed))
    assert not history.sees(agent_at(3), at(5, owner))
    assert not history.sees(
        agent_at(3), at(5, bot, reply_markup=history.agent_markup(agent_at(5)).to_dict())
    )
    assert not history.sees(agent_at(5), at(None, owner))
