import json

from typing import TYPE_CHECKING

import pytest

from inoue.ai.known import Known, Marked, Rewind, marked, read, rewind_point
from tests.fakes import COMPACT, transcript

if TYPE_CHECKING:
    from pathlib import Path

SESSION = '9b2f7c4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f'
OWNER = {'name': 'Host', 'role': 'owner'}
BOT = {'name': 'Bot', 'role': 'bot'}
ALICE = {'name': 'Alice'}
PHOTO = {'kind': 'photo', 'mime': 'image/jpeg'}
WIDGET = {'data': '1'}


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
        (
            'user',
            tool_result(
                [
                    {'id': 7, 'from': OWNER, 'forwarded_from': ALICE, 'forwarded_text': 'news'},
                    {'id': 8, 'from': ALICE, 'date': 'd', 'media': PHOTO},
                    {'id': 6, 'from': BOT, 'widget': WIDGET},
                ]
            ),
        ),
        ('assistant', [{'type': 'thinking', 'thinking': 'T', 'signature': 's'}, *answer('A')]),
    )
    return Known.read(SESSION, str(tmp_path))


def test_an_answer_of_the_bot_refers_to_the_message_it_answered(known: Known):
    assert known.fold({'id': 11, 'from': BOT, 'text': 'A'}) == {'id': 11, 'answer_to': 10}
    assert known.fold({'id': 12, 'from': BOT, 'text': 'T'}) == {'id': 12, 'answer_to': 10}


def test_a_rich_answer_of_the_bot_refers_to_the_message_it_answered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 10, 'from': OWNER, 'text': 'q'})),
        ('assistant', answer('[[markdown]]# A')),
        ('assistant', answer('[[markdown]]# lost')),
        ('assistant', answer('plain')),
    )
    ids = {'[[markdown]]# A': 11, 'plain': 13}
    known = Known.read(SESSION, str(tmp_path)).sent(ids.get)
    rich = {'blocks': [{'type': 'heading', 'text': 'A', 'size': 1}]}
    assert known.rich == {11: 10}
    assert known.fold({'id': 11, 'from': BOT, 'rich': rich}) == {'id': 11, 'answer_to': 10}
    assert known.is_own({'id': 11, 'from': BOT, 'rich': rich})
    # The bot recorded no id for this rich message, and someone else sent that one.
    for m in ({'id': 12, 'from': BOT, 'rich': rich}, {'id': 11, 'from': OWNER, 'rich': rich}):
        assert known.fold(m) == m
        assert not known.is_own(m)


@pytest.mark.parametrize(
    ('text', 'answer'),
    [
        ('hi', Marked('hi', None, False)),
        (' [[reply_to:5]] hi', Marked('hi', 5, False)),
        ('[[markdown]]\n# hi', Marked('# hi', None, True)),
        ('[[markdown]] [[reply_to:5]]hi', Marked('hi', 5, True)),
        ('[[reply_to:5]][[markdown]]', Marked('', 5, True)),
        ('hi [[markdown]]', Marked('hi [[markdown]]', None, False)),
    ],
)
def test_the_marks_that_start_a_text_tell_how_it_goes_out(text: str, answer: Marked):
    assert marked(text) == answer


def test_a_message_that_a_prompt_or_a_tool_result_held_appears_as_its_id(known: Known):
    assert known.fold({'id': 9, 'from': ALICE, 'date': 'd', 'text': 'hi'}) == {'id': 9}
    assert known.fold({'id': 8, 'from': ALICE, 'media': PHOTO}) == {'id': 8}
    assert known.fold({'id': 6, 'from': BOT, 'widget': WIDGET}) == {'id': 6}
    forwarded = {'id': 7, 'from': OWNER, 'forwarded_from': ALICE, 'forwarded_text': 'news'}
    assert known.fold(forwarded) == {'id': 7}


@pytest.mark.parametrize(
    'm',
    [
        # Someone other than the bot wrote the text of an answer.
        {'id': 12, 'from': OWNER, 'text': 'A'},
        {'id': 9, 'from': ALICE, 'text': 'edited'},
        {'id': 7, 'from': OWNER, 'forwarded_from': ALICE, 'forwarded_text': 'edited'},
        # A turn with the shell gives the path of the file.
        {'id': 8, 'from': ALICE, 'media': {**PHOTO, 'path': 'attachments/a.jpg'}},
        # The widget's data changed after the context held it.
        {'id': 6, 'from': BOT, 'widget': {'data': '2'}},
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


def test_a_message_that_joined_a_turn_is_held_while_the_turn_answers_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'message': {'id': 2, 'text': 'b'}}])),
        ('assistant', answer('A')),
    )
    known = Known.read(SESSION, str(tmp_path))
    assert known.fold({'id': 2, 'from': OWNER, 'text': 'b'}) == {'id': 2}
    assert known.fold({'id': 3, 'from': BOT, 'text': 'A'}) == {'id': 3, 'answer_to': 1}


def entries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *items: tuple[str, object]):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(tmp_path, str(tmp_path), SESSION, *items)
    return read(SESSION, str(tmp_path))


@pytest.fixture
def turns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    return entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', answer('A')),
        ('user', prompt(event='wake', date='d', turns_left=9)),
        ('user', tool_result([{'id': 5, 'from': ALICE, 'text': 'hi'}])),
        (
            'assistant',
            [{'type': 'thinking', 'thinking': 'T', 'signature': 's'}, *answer('[[reply_to:5]] W')],
        ),
        ('user', prompt(message={'id': 7, 'text': 'b'})),
        ('assistant', answer('B')),
    )


def test_a_rewind_drops_the_turn_of_a_prompt_from_the_first_message_on(turns: list):
    assert rewind_point(turns, 7, {7: 'b'}, (), 7) == Rewind(turns[4].uuid, 1)


def test_a_rewind_drops_the_turn_that_wrote_an_answer_it_removes(turns: list):
    assert rewind_point(turns, 6, {6: 'W'}, {'W'}, 7) == Rewind(turns[1].uuid, 1)
    assert rewind_point(turns, 6, {6: 'T'}, {'T'}, 7) == Rewind(turns[1].uuid, 1)


def test_a_rewind_drops_the_turn_whose_tool_result_held_a_message_it_removes(turns: list):
    assert rewind_point(turns, 5, {5: 'hi'}, (), 7) == Rewind(turns[1].uuid, 1)
    # The message of another chat with the same id has another text.
    assert rewind_point(turns, 5, {5: 'other'}, (), 7) == Rewind(turns[4].uuid, 1)


def test_a_rewind_drops_the_turn_that_a_message_it_removes_joined(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'message': {'id': 2, 'text': 'b'}}])),
        ('assistant', answer('A')),
        ('user', prompt(message={'id': 4, 'text': 'c'})),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'message': {'id': 6, 'text': 'd'}}])),
        ('assistant', answer('C')),
        ('user', prompt(message={'id': 8, 'text': 'e'})),
    )
    # The session answered the message that joined the turn before.
    assert rewind_point(ms, 6, {6: 'd'}, (), 8) == Rewind(ms[3].uuid, 2)


def test_a_rewind_of_messages_that_no_turn_holds_keeps_the_context(turns: list):
    assert rewind_point(turns, 8, {8: 'c'}, (), 7) is None


def test_a_rewind_keeps_at_least_one_entry(turns: list):
    with pytest.raises(ValueError, match='nothing before message 1'):
        rewind_point(turns, 1, {1: 'a'}, (), 7)


def test_a_rewind_after_a_compaction_may_keep_only_its_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        COMPACT,
        ('user', prompt(message={'id': 10, 'from': OWNER, 'text': 'x'})),
        ('assistant', answer('X')),
    )
    assert rewind_point(ms, 10, {10: 'x'}, (), 10) == Rewind(ms[0].uuid, 9)
    with pytest.raises(ValueError, match='before its last compaction'):
        rewind_point(ms, 5, {}, (), 10)


def test_a_rewind_past_the_messages_that_a_summary_may_hold_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        COMPACT,
        ('user', prompt(event='wake', date='d', turns_left=9)),
        ('assistant', answer('W')),
    )
    with pytest.raises(ValueError, match='before its last compaction'):
        rewind_point(ms, 3, {}, (), 3)
    assert rewind_point(ms, 4, {4: 'W'}, {'W'}, 3) == Rewind(ms[0].uuid, 3)
