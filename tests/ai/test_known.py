import json

from typing import TYPE_CHECKING

import pytest

from inoue.ai.chat_tools import SEND_TOOL, STICKERS_TOOL, Ref
from inoue.ai.known import (
    SYNTHETIC,
    Known,
    Marked,
    held,
    marked,
    read,
    rewind_point,
    transcript_path,
)
from tests.fakes import COMPACT, send_call, transcript

if TYPE_CHECKING:
    from collections.abc import Mapping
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


def said(api_id: str, *content: Mapping[str, object]) -> dict[str, object]:
    '''The fields of the message of Claude that the API gave `api_id`.'''
    return {'id': api_id, 'content': list(content)}


THOUGHT = {'type': 'thinking', 'thinking': 'T', 'signature': 's'}


@pytest.fixture
def known(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Known:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'old'})),
        ('assistant', said('old', *answer('old answer'))),
        COMPACT,
        ('assistant', said('m', *answer('M'))),
        ('user', prompt(message={'text': 'from an earlier version'})),
        ('assistant', said('b', *answer('B'))),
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
        ('assistant', said('a', THOUGHT, *answer('A'))),
    )
    return Known.read(SESSION, str(tmp_path))


def test_an_answer_of_the_bot_is_held_by_the_id_of_its_message(known: Known):
    # The thinking and the text of one message of Claude went out as two
    # messages.
    known = known.posted([(11, 'a'), (12, 'a')])
    rich = {'blocks': [{'type': 'heading', 'text': 'A', 'size': 1}]}
    assert known.fold({'id': 11, 'from': BOT, 'rich': rich}) == {'id': 11}
    assert known.fold({'id': 12, 'from': BOT, 'text': 'T'}) == {'id': 12}
    assert known.is_own({'id': 11, 'from': BOT, 'rich': rich})
    assert list(known.answers) == ['m', 'b', 'a']
    # Another message of the bot with the text of an answer is no answer.
    m = {'id': 13, 'from': BOT, 'text': 'A'}
    assert known.fold(m) == m
    assert not known.is_own(m)


ERROR = 'API Error: 529 Overloaded'


def failed(api_id: str) -> dict[str, object]:
    '''The fields of the message that the CLI wrote for an error of the API.'''
    return {**said(api_id, *answer(ERROR)), 'model': SYNTHETIC}


def test_the_post_of_an_error_of_the_api_is_a_message_that_the_context_lacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'q'})),
        ('assistant', said('a', *answer('A'))),
        ('user', prompt(event='wake', date='d')),
        ('assistant', failed('e')),
    )
    known = Known.read(SESSION, str(tmp_path))
    assert list(known.answers) == ['a']
    m = {'id': 3, 'from': BOT, 'text': ERROR}
    assert known.fold(m) == m
    assert not known.is_own(m)


TEXT = {'type': 'text', 'text': 'Give one of `path`, `message_id`, `sticker` and `dice`.'}


@pytest.fixture
def sends(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Known:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'q'})),
        *send_call('t', {'to': '#1', 'text': 'hi'}, 4),
        *send_call('w', {'widget': {'path': 'w.html', 'data': '1'}}, 5),
        *send_call('s', {'sticker': 'cats/1'}, 7, sticker='cats/1', noted_at='T', note='a cat'),
        # The call failed.
        ('assistant', [{'type': 'tool_use', 'id': 'f', 'name': SEND_TOOL, 'input': {}}]),
        ('user', [{'type': 'tool_result', 'tool_use_id': 'f', 'content': [TEXT]}]),
    )
    return Known.read(SESSION, str(tmp_path))


def test_a_message_that_the_send_tool_sent_is_own_and_appears_as_its_id(sends: Known):
    post = {'id': 4, 'from': {**BOT, 'agent': 'claw'}, 'channel': '#1', 'note': 'hi'}
    widget = {'id': 5, 'from': BOT, 'widget': WIDGET}
    assert (sends.fold(post), sends.fold(widget)) == ({'id': 4}, {'id': 5})
    assert sends.is_own(post)
    assert sends.is_own(widget)
    # The widget's data changed after the call sent it.
    changed = {**widget, 'widget': {'data': '2'}}
    assert sends.fold(changed) == changed
    other = {'id': 6, 'from': {**BOT, 'agent': 'lane'}, 'note': 'hi'}
    assert sends.fold(other) == other
    assert not sends.is_own(other)


def test_a_note_that_the_send_tool_gave_is_held(sends: Known):
    assert sends.holds_note('cats/1', {'noted_at': 'T', 'note': 'a cat'})
    m = {'id': 8, 'from': ALICE, 'media': sticker('cats/1', 'a cat')}
    assert sends.unnoted(m) == m | {'media': sticker('cats/1', True)}


@pytest.mark.parametrize(
    ('text', 'answer'),
    [
        ('hi', Marked('hi', None, None)),
        (' [[reply_to:5]] hi', Marked('hi', Ref(5), None)),
        ('[[markdown]]\n# hi', Marked('# hi', None, '# hi')),
        ('[[markdown]] [[reply_to:5]]hi', Marked('hi', Ref(5), 'hi')),
        ('[[reply_to:5]][[markdown]]', Marked('', Ref(5), '')),
        ('hi [[markdown]]', Marked('hi [[markdown]]', None, None)),
    ],
)
def test_the_marks_that_start_a_text_tell_how_it_goes_out(text: str, answer: Marked):
    assert marked(text) == answer


@pytest.mark.parametrize(
    'text',
    [
        '**身体\N{FULLWIDTH COLON}**我自己还好',
        '它在**「重点」**里',
        '改 `known.py` 就行',
        '见 [文档](https://example.com/a)',
        '## 结论\n\n可以',
        '| a | b |\n| --- | :-: |\n| 1 | 2 |',
        '~~旧方案~~',
        '答案是 ||42||',
        '> 引用\n\n回答',
        '先这样\n\n```\nls\n```',
        '$$\nx^2\n$$',
        '面积是 $\\pi r^2$',
    ],
)
def test_a_text_formatted_in_markdown_goes_out_as_a_rich_message(text: str):
    assert marked(text) == Marked(text, None, text)
    assert marked(f'[[reply_to:5]] {text}') == Marked(text, Ref(5), text)


@pytest.mark.parametrize(
    'text',
    [
        '- 一\n- 二\n\n1. 三',
        '这是 *斜体* 和 _斜体_',
        '__init__ 和 foo_bar_baz',
        '2*3*4 = 24, a * b * c',
        'f(*args, **kwargs)',
        '花了 $5 和 $6、价格是$100、汇率$7',
        '~/lark/dev/inoue、~/lark/dev',
        '《~那天~》',
        '填空 ____ 和 ____',
        '#42 修好了',
        'a == b 且 a || b || c',
        '---\n\n    缩进',
        '`` 和 ` 单独',
    ],
)
def test_a_text_without_markdown_formatting_goes_out_plain(text: str):
    assert marked(text) == Marked(text, None, None)


@pytest.mark.parametrize(
    ('text', 'answer'),
    [
        ('a_b.\n\n[[markdown]]\n# hi', Marked('a_b.\n\n# hi', None, 'a\\_b\\.\n\n# hi')),
        ('[[reply_to:5]] a\n  [[markdown]] # hi', Marked('a\n\n# hi', Ref(5), 'a\n\n# hi')),
        ('a\n[[markdown]]', Marked('a', None, 'a')),
        # A text takes the mark once.
        ('[[markdown]] a\n[[markdown]] b', Marked(rest := 'a\n[[markdown]] b', None, rest)),
    ],
)
def test_a_markdown_mark_that_starts_a_later_line_leaves_the_text_before_it_plain(
    text: str, answer: Marked
):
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


def sticker(address: str, note: str | bool | None = None) -> dict[str, object]:
    media: dict[str, object] = {'kind': 'sticker', 'emoji': '🥰', 'sticker': address}
    match note:
        case None:
            return media
        case True:
            return media | {'note': True}
        case _:
            return media | {'noted_at': 'T', 'note': note}


@pytest.fixture
def noted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Known:
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    listing = {
        'pack': 'cats',
        'title': 'Cats',
        'stickers': [
            {'number': 1, 'emoji': '🥰', 'note': True},
            {'number': 2, 'emoji': '😭', 'noted_at': 'T', 'note': 'crying'},
            {'number': 3, 'emoji': None},
        ],
    }
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'media': sticker('cats/0', 'old')})),
        COMPACT,
        ('user', prompt(message={'id': 2, 'from': OWNER, 'media': sticker('cats/1', 'a cat')})),
        ('user', tool_result([{'id': 3, 'from': ALICE, 'media': sticker('cats/2', 'a dog')}])),
        # The pack has put another sticker at cats/2 since.
        ('user', tool_result(listing)),
        ('user', prompt(message={'id': 4, 'from': OWNER, 'media': sticker('cats/1', True)})),
    )
    return Known.read(SESSION, str(tmp_path))


def test_a_note_that_the_context_holds_last_at_its_sticker_appears_as_true(noted: Known):
    m = {'id': 5, 'from': ALICE, 'media': sticker('cats/1', 'a cat')}
    assert noted.unnoted(m) == m | {'media': sticker('cats/1', True)}
    m = {'id': 5, 'from': ALICE, 'media': sticker('cats/2', 'crying')}
    assert noted.unnoted(m) == m | {'media': sticker('cats/2', True)}
    entry = {'number': 2, 'emoji': '😭', 'noted_at': 'T', 'note': 'crying'}
    assert noted.unnoted({'pack': 'cats', 'stickers': [entry]}) == {
        'pack': 'cats',
        'stickers': [{'number': 2, 'emoji': '😭', 'note': True}],
    }


@pytest.mark.parametrize(
    'media',
    [
        # The context holds a later note at cats/2.
        sticker('cats/2', 'a dog'),
        # The context held the note before its compaction.
        sticker('cats/0', 'old'),
        # The context held cats/3 without a note.
        sticker('cats/3', 'a cow'),
        sticker('cats/4', 'a pig'),
        sticker('cats/3'),
    ],
)
def test_a_note_that_the_context_lacks_at_its_sticker_appears_in_full(
    noted: Known, media: dict[str, object]
):
    m = {'id': 5, 'from': ALICE, 'media': media}
    assert noted.unnoted(m) == m


def test_a_message_whose_note_a_prompt_gave_as_true_is_held_with_its_note(noted: Known):
    assert noted.fold({'id': 4, 'from': OWNER, 'media': sticker('cats/1', 'a cat')}) == {'id': 4}
    # A note that changed since the context held a message gives the message
    # again.
    m = {'id': 3, 'from': ALICE, 'media': sticker('cats/2', 'crying')}
    assert noted.fold(m) == m


def test_a_note_appears_in_full_only_the_first_time_that_a_prompt_gives_it(
    noted: Known, tmp_path: Path
):
    fox = sticker('cats/5', 'a fox')
    prompt_fields = {
        'message': {'id': 5, 'from': ALICE, 'media': fox},
        'joined': [{'message': {'id': 6, 'from': ALICE, 'media': fox}}],
        'missed': [{'id': 7, 'from': ALICE, 'media': fox}],
    }
    unnoted = noted.unnoted(prompt_fields)
    assert unnoted == {
        'message': {'id': 5, 'from': ALICE, 'media': fox},
        'joined': [{'message': {'id': 6, 'from': ALICE, 'media': sticker('cats/5', True)}}],
        'missed': [{'id': 7, 'from': ALICE, 'media': sticker('cats/5', True)}],
    }
    # The context then holds each message with its note.
    transcript(tmp_path, str(tmp_path), SESSION, ('user', prompt(**unnoted)))
    known = Known.read(SESSION, str(tmp_path))
    assert [known.fold(m) for m in prompt_fields['missed']] == [{'id': 7}]


def test_a_note_that_the_stickers_tool_wrote_is_held(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))

    def call(id: str, args: Mapping[str, object], result: object) -> tuple[tuple[str, object], ...]:
        use = {'type': 'tool_use', 'id': id, 'name': STICKERS_TOOL, 'input': args}
        text = {'type': 'text', 'text': json.dumps(result)}
        return ('assistant', [use]), (
            'user',
            [{'type': 'tool_result', 'tool_use_id': id, 'content': [text]}],
        )

    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'media': sticker('cats/1', 'a cat')})),
        *call('a', {'note': 'a fox', 'message_id': 1}, {'sticker': 'cats/1', 'noted_at': 'U'}),
    )
    known = Known.read(SESSION, str(tmp_path))
    assert known.holds_note('cats/1', {'noted_at': 'U', 'note': 'a fox'})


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
        ('assistant', said('y', *answer('Y'))),
    )
    return Known.read(SESSION, str(tmp_path)).posted([(22, 'y')])


def test_a_prompt_leaves_out_the_chat_bot_and_sender_that_the_context_holds(context: Known):
    message = {'id': 22, 'from': OWNER, 'text': 'z'}
    assert context.trim({'chat': CHAT, 'bot': ME, 'message': message, 'shell': True}) == {
        'message': {'id': 22, 'text': 'z'},
        'shell': True,
    }


def test_a_prompt_gives_every_sender_but_the_owner_again(context: Known):
    known = context.seen({'message': {'id': 22, 'from': ALICE, 'text': 'z'}})
    message = {'id': 23, 'from': ALICE, 'text': 'w'}
    assert known.trim({'message': message}) == {'message': message}


def test_a_prompt_gives_the_chat_bot_and_sender_that_changed(context: Known):
    renamed = {**ME, 'name': 'Renamed'}
    message = {'id': 22, 'from': ALICE, 'text': 'z'}
    prompt = {'chat': {'type': 'group', 'title': 'g'}, 'bot': renamed, 'message': message}
    assert context.trim(prompt) == prompt


def test_the_message_of_a_prompt_without_its_sender_is_held(context: Known):
    assert context.fold({'id': 21, 'from': OWNER, 'text': 'y'}) == {'id': 21}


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


def test_an_answer_after_a_compaction_in_the_middle_of_its_turn_is_held(known: Known):
    # The compaction removed the prompt of the turn and the answers before it.
    known = known.posted([(4, 'm')])
    assert known.fold({'id': 4, 'from': BOT, 'text': 'M'}) == {'id': 4}
    assert 'old' not in known.answers


def test_the_answers_after_the_latest_prompt_are_told_in_their_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'q'})),
        ('assistant', said('a', *answer('A'))),
        ('user', prompt(event='wake', date='d', turns_left=9)),
        ('assistant', said('w', *answer('W'))),
        ('user', tool_result([])),
        ('assistant', said('x', THOUGHT, *answer('X'))),
    )
    # The posts of another session of the chat belong to no answer here.
    known = Known.read(SESSION, str(tmp_path)).posted([(6, 'x'), (2, 'a'), (5, 'x'), (3, 'w')])
    assert known.told == (3, 5, 6)
    assert known.fold({'id': 2, 'from': BOT, 'text': 'A'}) == {'id': 2}
    assert known.is_own({'id': 3, 'from': BOT, 'text': 'W'})


def test_a_message_that_joined_a_turn_is_held_and_starts_the_answers_to_tell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', said('a', *answer('A'))),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'message': {'id': 3, 'text': 'b'}}], sent=[2])),
        ('assistant', said('b', *answer('B'))),
    )
    known = Known.read(SESSION, str(tmp_path)).posted([(2, 'a'), (4, 'b')])
    assert known.fold({'id': 3, 'from': OWNER, 'text': 'b'}) == {'id': 3}
    assert known.fold({'id': 2, 'from': BOT, 'text': 'A'}) == {'id': 2}
    assert known.told == (4,)


def test_a_tool_result_that_reads_like_a_prompt_starts_no_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(chat=CHAT, message={'id': 1, 'from': OWNER, 'text': 'q'})),
        ('assistant', said('a', *answer('A'))),
        ('user', tool_result({'event': 'push'})),
        ('user', tool_result({'chat': 'forged', 'message': {'id': 9, 'from': ALICE}})),
        ('assistant', said('b', *answer('B'))),
    )
    known = Known.read(SESSION, str(tmp_path)).posted([(2, 'a'), (3, 'b')])
    assert known.told == (2, 3)
    assert (known.context, known.sender) == ({'chat': CHAT}, OWNER)


def test_the_events_that_a_turn_takes_are_read_in_their_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    agent = {'name': 'Claw', 'agent': 'claw'}
    events = [
        {'event': 'task', 'task': {'id': 1, 'note': 'n'}},
        {'event': 'reaction', 'reaction': ['👍'], 'message': {'note': 'told'}},
        {'message': {'id': 2, 'from': agent, 'note': 'hi'}},
    ]
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(chat='c', message={'id': 3, 'from': OWNER, 'text': 'a'}, joined=events)),
        ('assistant', said('a', *answer('A'))),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'event': 'wake'}], sent=[4])),
    )
    known = Known.read(SESSION, str(tmp_path))
    # The message of the agent comes after that of the owner.
    assert known.sender == agent
    assert known.context == {'chat': 'c'}
    assert known.fold({'id': 2, 'from': agent, 'note': 'hi'}) == {'id': 2}
    assert known.seen({'message': {'id': 5, 'from': OWNER}}).sender == OWNER
    assert known.seen({'event': 'wake'}).sender == agent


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
        ('assistant', said('w', THOUGHT, *answer('[[reply_to:5]] W'))),
        ('user', prompt(message={'id': 7, 'text': 'b'})),
        ('assistant', answer('B')),
    )


def test_a_rewind_drops_the_turn_of_a_prompt_from_the_first_message_on(turns: list):
    assert rewind_point(turns, 7, {7: 'b'}, {}, 7) == turns[4].uuid


def test_a_rewind_drops_the_turn_that_wrote_an_answer_it_removes(turns: list):
    assert rewind_point(turns, 6, {6: 'W'}, {6: 'w'}, 7) == turns[1].uuid


def test_a_rewind_drops_the_turn_whose_tool_result_held_a_message_it_removes(turns: list):
    assert rewind_point(turns, 5, {5: 'hi'}, {}, 7) == turns[1].uuid
    # The message of another chat with the same id has another text.
    assert rewind_point(turns, 5, {5: 'other', 7: 'b'}, {}, 7) == turns[4].uuid


def test_a_rewind_drops_the_turn_that_sent_a_message_it_removes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', answer('A')),
        ('user', prompt(event='wake', date='d')),
        *send_call('s', {'sticker': 'cats_by_bot/1'}, 3),
        ('user', prompt(message={'id': 4, 'text': 'b'})),
        ('assistant', answer('B')),
    )
    assert rewind_point(ms, 3, {3: None}, {}, 4) == ms[1].uuid
    assert held(ms, {3: None, 9: None}, {}, 4) == {3}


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
    assert rewind_point(ms, 6, {6: 'd'}, {}, 8) == ms[3].uuid


def test_a_rewind_drops_the_turn_that_took_a_message_it_removes_with_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', answer('A')),
        (
            'user',
            prompt(
                message={'id': 4, 'text': 'c'},
                joined=[{'event': 'task'}, {'message': {'id': 3, 'text': 'b'}}],
            ),
        ),
        ('assistant', answer('C')),
        ('user', prompt(event='wake', joined=[{'message': {'id': 6, 'text': 'd'}}])),
        ('user', tool_result([])),
        ('added', prompt(joined=[{'event': 'task'}, {'message': {'note': 'told'}}])),
        ('assistant', answer('W')),
    )
    assert rewind_point(ms, 3, {3: 'b'}, {}, 6) == ms[1].uuid
    assert rewind_point(ms, 6, {6: 'd'}, {}, 6) == ms[3].uuid


def test_a_rewind_takes_no_tool_result_for_the_start_of_a_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', answer('A')),
        ('user', prompt(message={'id': 4, 'text': 'c'})),
        ('user', tool_result({'event': 'push'})),
        ('user', tool_result({'message': {'id': 2}})),
        ('assistant', said('w', *answer('W'))),
    )
    assert rewind_point(ms, 5, {5: 'W'}, {5: 'w'}, 4) == ms[1].uuid


def test_a_rewind_of_messages_that_no_turn_holds_keeps_the_context(turns: list):
    assert rewind_point(turns, 8, {8: 'c'}, {}, 7) is None


def test_a_rewind_keeps_at_least_one_entry(turns: list):
    with pytest.raises(ValueError, match='nothing before message 1'):
        rewind_point(turns, 1, {1: 'a'}, {}, 7)


def test_the_context_holds_only_the_messages_that_a_turn_holds(turns: list):
    gone = {5: 'hi', 6: 'W', 7: 'b', 8: 'c'}
    assert held(turns, gone, {6: 'w'}, 7) == {5, 6, 7}
    # A turn holds a message of the record only with its text.
    assert held(turns, {5: 'other'}, {}, 7) == set()


def test_no_turn_holds_the_post_of_an_error_of_the_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', said('a', *answer('A'))),
        ('user', prompt(event='wake', date='d')),
        ('assistant', failed('e')),
    )
    assert held(ms, {3: ERROR}, {3: 'e'}, 2) == set()


def test_a_rewind_of_the_first_turn_fails_although_its_later_messages_can_go(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        ('assistant', said('a', *answer('A'))),
    )
    gone = {2: '/name x', 3: 'A', 4: 'named'}
    with pytest.raises(ValueError, match='nothing before message 2'):
        rewind_point(ms, 2, gone, {3: 'a'}, 3)
    assert held(ms, gone, {3: 'a'}, 3) == {3}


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
    assert rewind_point(ms, 10, {10: 'x'}, {}, 10) == ms[0].uuid
    with pytest.raises(ValueError, match='before its last compaction'):
        rewind_point(ms, 5, {}, {}, 10)


def test_a_rewind_past_the_messages_that_a_summary_may_hold_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    ms = entries(
        monkeypatch,
        tmp_path,
        ('user', prompt(message={'id': 1, 'from': OWNER, 'text': 'a'})),
        COMPACT,
        ('user', prompt(event='wake', date='d', turns_left=9)),
        ('assistant', said('w', *answer('W'))),
    )
    with pytest.raises(ValueError, match='before its last compaction'):
        rewind_point(ms, 3, {}, {}, 3)
    assert rewind_point(ms, 4, {4: 'W'}, {4: 'w'}, 3) == ms[0].uuid


def test_the_summary_of_a_compaction_may_hold_the_messages_before_its_first_turn(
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
    assert held(ms, {5: 'e', 10: 'x', 12: 'y'}, {}, 10) == {5, 10}


def test_a_message_that_a_prompt_gives_by_reference_keeps_its_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    transcript(
        tmp_path,
        str(tmp_path),
        SESSION,
        ('user', prompt(message={'id': 3, 'from': OWNER, 'text': 'a'})),
        ('user', prompt(event='reaction', message={'id': 3})),
    )
    known = Known.read(SESSION, str(tmp_path))
    assert known.fold({'id': 3, 'from': OWNER, 'text': 'a'}) == {'id': 3}


def test_the_transcript_lies_in_the_config_directory_of_claude_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    path = transcript_path('sid', '/a')
    assert (path.parent.parent, path.name) == (tmp_path / 'projects', 'sid.jsonl')


def test_the_transcript_of_a_long_directory_lies_where_claude_code_hashed_its_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    cwd = '/a' * 150
    computed = transcript_path('sid', cwd)
    assert len(computed.parent.name) > 200
    hashed = tmp_path / 'projects' / f'{computed.parent.name[:200]}-other'
    hashed.mkdir(parents=True)
    (hashed / 'sid.jsonl').touch()
    assert transcript_path('sid', cwd) == hashed / 'sid.jsonl'


def test_the_transcript_of_a_long_directory_lies_where_its_session_file_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))
    cwd = '/a' * 150
    prefix = transcript_path('sid', cwd).parent.name[:200]
    paths = [tmp_path / 'projects' / f'{prefix}-{suffix}' / f'{suffix}.jsonl' for suffix in 'ab']
    for path in paths:
        path.parent.mkdir(parents=True)
        path.touch()
    assert [transcript_path(suffix, cwd) for suffix in 'ab'] == paths
