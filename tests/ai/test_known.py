import json

from typing import TYPE_CHECKING

import pytest

from inoue.ai.known import Known
from tests.fakes import COMPACT, transcript

if TYPE_CHECKING:
    from pathlib import Path

SESSION = '9b2f7c4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f'
OWNER = {'name': 'Host', 'role': 'owner'}
BOT = {'name': 'Bot', 'role': 'bot'}
ALICE = {'name': 'Alice'}
PHOTO = {'kind': 'photo', 'mime': 'image/jpeg'}


def prompt(**fields: object) -> str:
    return json.dumps(fields, ensure_ascii=False)


def tool_result(value: object) -> list[dict[str, object]]:
    text = {'type': 'text', 'text': json.dumps(value, ensure_ascii=False)}
    return [{'type': 'tool_result', 'tool_use_id': '1', 'content': [text]}]


def answer(text: str) -> list[dict[str, object]]:
    return [{'type': 'text', 'text': text}]


@pytest.fixture
def known(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Known:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'old'})),
        ('assistant', answer('old answer')),
        COMPACT,
        ('user', prompt(message={'text': 'from an earlier version'})),
        ('assistant', answer('B')),
        (
            'user',
            prompt(
                message={'id': 10, 'from': OWNER, 'text': 'q'},
                reply_to={'id': 9, 'from': ALICE, 'text': 'hi'},
            ),
        ),
        ('user', tool_result([{'id': 8, 'from': ALICE, 'date': 'd', 'media': PHOTO}])),
        ('assistant', answer('A')),
    )
    return Known.read(SESSION, str(tmp_path))


def test_an_answer_of_the_bot_refers_to_the_message_it_answered(known: Known):
    assert known.fold({'id': 11, 'from': BOT, 'text': 'A'}) == {'id': 11, 'answer_to': 10}


def test_a_message_that_a_prompt_or_a_tool_result_held_appears_as_its_id(known: Known):
    assert known.fold({'id': 9, 'from': ALICE, 'date': 'd', 'text': 'hi'}) == {'id': 9}
    assert known.fold({'id': 8, 'from': ALICE, 'media': PHOTO}) == {'id': 8}


@pytest.mark.parametrize(
    'm',
    [
        # Someone other than the bot wrote the text of an answer.
        {'id': 12, 'from': OWNER, 'text': 'A'},
        {'id': 9, 'from': ALICE, 'text': 'edited'},
        # A turn with the shell gives the path of the file.
        {'id': 8, 'from': ALICE, 'media': {**PHOTO, 'path': 'attachments/a.jpg'}},
        # The compaction left these out of the context.
        {'id': 1, 'from': OWNER, 'text': 'old'},
        {'id': 2, 'from': BOT, 'text': 'old answer'},
        # The prompt that this answered named no id.
        {'id': 3, 'from': BOT, 'text': 'B'},
    ],
)
def test_a_message_that_the_context_lacks_appears_in_full(known: Known, m: dict[str, object]):
    assert known.fold(m) == m


def test_a_session_without_a_transcript_knows_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    m = {'id': 9, 'from': ALICE, 'text': 'hi'}
    assert Known.read(SESSION, str(tmp_path)).fold(m) == m


CHAT = {'type': 'private', 'peer': OWNER}
ME = {'name': 'Bot', 'username': 'bot'}


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Known:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        (
            'user',
            prompt(chat={'type': 'old'}, bot=ME, message={'id': 1, 'from': ALICE, 'text': 'a'}),
        ),
        COMPACT,
        ('user', prompt(chat=CHAT, bot=ME, message={'id': 20, 'from': OWNER, 'text': 'x'})),
        ('assistant', answer('X')),
        ('user', prompt(message={'id': 21, 'text': 'y'})),
        ('assistant', answer('Y')),
    )
    return Known.read(SESSION, str(tmp_path))


def test_a_prompt_leaves_out_the_chat_bot_and_sender_that_the_context_holds(context: Known):
    message = {'id': 22, 'from': OWNER, 'text': 'z'}
    assert context.trim({'chat': CHAT, 'bot': ME, 'message': message, 'shell': True}) == {
        'message': {'id': 22, 'text': 'z'},
        'shell': True,
    }


def test_a_prompt_gives_the_chat_bot_and_sender_that_changed(context: Known):
    renamed = {**ME, 'name': 'Renamed'}
    message = {'id': 22, 'from': ALICE, 'text': 'z'}
    prompt = {'chat': {'type': 'group', 'title': 'g'}, 'bot': renamed, 'message': message}
    assert context.trim(prompt) == prompt


def test_the_message_of_a_prompt_without_its_sender_is_held(context: Known):
    assert context.fold({'id': 21, 'from': OWNER, 'text': 'y'}) == {'id': 21}
    assert context.fold({'id': 22, 'from': BOT, 'text': 'Y'}) == {'id': 22, 'answer_to': 21}


def test_a_compaction_drops_the_chat_bot_and_sender_it_summarized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(chat=CHAT, bot=ME, message={'id': 1, 'from': OWNER, 'text': 'a'})),
        COMPACT,
    )
    p = {'chat': CHAT, 'bot': ME, 'message': {'id': 2, 'from': OWNER, 'text': 'b'}}
    assert Known.read(SESSION, str(tmp_path)).trim(p) == p


def test_an_answer_of_a_turn_without_a_message_refers_to_no_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'q'})),
        ('assistant', answer('A')),
        ('user', prompt(event='wake', date='d', turns_left=9)),
        ('assistant', answer('W')),
    )
    known = Known.read(SESSION, str(tmp_path))
    assert known.fold({'id': 2, 'from': BOT, 'text': 'A'}) == {'id': 2, 'answer_to': 1}
    assert known.fold({'id': 3, 'from': BOT, 'text': 'W'}) == {'id': 3}
    assert known.is_answer({'id': 3, 'from': BOT, 'text': 'W'})
    assert not known.is_answer({'id': 4, 'from': OWNER, 'text': 'W'})
