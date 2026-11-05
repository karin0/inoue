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
