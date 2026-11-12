import json
import re

from typing import TYPE_CHECKING, Any, cast

import pytest

from inoue.ai import transcript
from inoue.ai.transcript import Transcript, TranscriptArgs
from tests.fakes import transcript as write

if TYPE_CHECKING:
    from pathlib import Path

    from claude_agent_sdk import HookContext, HookInput

SID = '00000000-0000-4000-8000-000000000000'
FORK = '00000000-0000-4000-8000-000000000001'


def entries() -> tuple[tuple[str, object], ...]:
    return (
        ('user', '{"message": {"id": 1, "text": "find the cat"}}'),
        ('assistant', [{'type': 'thinking', 'thinking': 'cat?'}]),
        ('assistant', [{'type': 'tool_use', 'id': 't', 'name': 'WebSearch', 'input': {'q': '猫'}}]),
        (
            'user',
            [
                {
                    'type': 'tool_result',
                    'tool_use_id': 't',
                    'content': [
                        {'type': 'text', 'text': 'x' * 5000 + 'the cat sat' + 'y' * 5000},
                        {'type': 'image', 'source': {'data': 'cat' * 100}},
                    ],
                }
            ],
        ),
        ('assistant', [{'type': 'text', 'text': 'Found it.'}]),
        ('compact', None),
        ('user', '{"message": {"id": 2, "text": "and the dog"}}'),
        ('added', '{"joined": [{"message": {"id": 3, "text": "or the bird"}}]}'),
        ('called', '[inoue edit {"message_id": 812}: "Done."]'),
    )


async def search(tmp_path: Path, args: TranscriptArgs, reported: str = SID) -> list[dict[str, Any]]:
    '''Searches the transcript of `SID` from a session whose hook reports the
    transcript of `reported`.'''
    write(tmp_path, str(tmp_path), SID, *entries())
    [path] = (tmp_path / 'projects').glob(f'*/{SID}.jsonl')
    t = Transcript(SID)
    [hook] = t.hook().hooks
    await hook(
        cast(
            'HookInput',
            {
                'hook_event_name': 'PreToolUse',
                'transcript_path': str(path.with_name(f'{reported}.jsonl')),
            },
        ),
        None,
        cast('HookContext', {}),
    )
    result = await t.tool().handler(args)
    return json.loads(result['content'][0]['text'])


async def test_a_search_finds_what_compaction_left_out_with_its_neighbors(tmp_path: Path):
    found = await search(tmp_path, {'pattern': 'cat sat', 'context': 1})
    assert [(e['n'], e['kind']) for e in found] == [
        (1, 'tool_use'),
        (2, 'tool_result'),
        (3, 'answer'),
    ]
    assert found[0]['text'] == 'WebSearch {"q": "猫"}'
    # The text around the match, with the image in place of its data.
    text = found[1]['text']
    assert len(text) == transcript.TEXT_LIMIT + 2
    assert text.startswith('…x')
    assert text.endswith('y…')
    assert 'the cat sat' in text
    assert 'catcat' not in text


async def test_a_search_reads_the_prompts_and_the_summary(tmp_path: Path):
    found = await search(tmp_path, {'pattern': r'"text": "(find|and)|continued', 'context': 0})
    assert [(e['n'], e['kind']) for e in found] == [(0, 'prompt'), (4, 'summary'), (5, 'prompt')]


async def test_a_search_reads_the_messages_that_joined_a_turn(tmp_path: Path):
    found = await search(tmp_path, {'pattern': 'the bird', 'context': 0})
    assert [(e['n'], e['kind']) for e in found] == [(6, 'prompt')]


async def test_a_search_reads_the_calls_that_a_shell_command_made(tmp_path: Path):
    found = await search(tmp_path, {'pattern': 'inoue edit', 'context': 0})
    assert [(e['n'], e['kind']) for e in found] == [(7, 'tool_use')]


async def test_a_fork_without_a_transcript_searches_the_one_of_its_session(tmp_path: Path):
    found = await search(tmp_path, {'pattern': 'continued', 'context': 0}, FORK)
    assert [(e['n'], e['kind']) for e in found] == [(4, 'summary')]


async def test_a_search_stops_at_its_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(transcript, 'MATCH_LIMIT', 2)
    found = await search(tmp_path, {'pattern': '.', 'context': 0})
    assert [e['n'] for e in found] == [0, 1]


async def test_a_bad_pattern_says_so(tmp_path: Path):
    with pytest.raises(ValueError, match='Bad pattern'):
        await search(tmp_path, {'pattern': '('})


@pytest.mark.parametrize('name', ['mcp__telegram__transcript', 'mcp__host__shell'])
def test_the_hook_runs_before_the_tool_and_the_shell_command_that_may_call_it(name: str):
    assert re.fullmatch(Transcript(SID).hook().matcher or '', name)


def test_the_hook_leaves_out_every_other_tool():
    assert not re.fullmatch(Transcript(SID).hook().matcher or '', 'mcp__telegram__chat')
