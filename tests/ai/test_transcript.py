import json

from typing import TYPE_CHECKING, Any

import pytest

from inoue.ai import transcript
from inoue.ai.transcript import TranscriptArgs, transcript_tool
from tests.fakes import transcript as write

if TYPE_CHECKING:
    from pathlib import Path


SID = '00000000-0000-4000-8000-000000000000'
NEW = '00000000-0000-4000-8000-000000000001'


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


@pytest.fixture(autouse=True)
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path))


async def search(
    tmp_path: Path, args: TranscriptArgs, session_id: str = SID
) -> list[dict[str, Any]]:
    '''Searches the transcript of `session_id`, where `SID` has one.'''
    write(tmp_path, str(tmp_path), SID, *entries())
    result = await transcript_tool(session_id, str(tmp_path)).handler(args)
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


async def test_a_session_without_a_transcript_finds_no_entry(tmp_path: Path):
    assert await search(tmp_path, {'pattern': '.', 'context': 0}, NEW) == []


async def test_a_search_stops_at_its_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(transcript, 'MATCH_LIMIT', 2)
    found = await search(tmp_path, {'pattern': '.', 'context': 0})
    assert [e['n'] for e in found] == [0, 1]


async def test_a_bad_pattern_says_so(tmp_path: Path):
    with pytest.raises(ValueError, match='Bad pattern'):
        await search(tmp_path, {'pattern': '('})
