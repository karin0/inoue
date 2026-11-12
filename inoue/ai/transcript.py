'''The tool that searches the transcript of a session, which keeps what
compaction leaves out of its context.'''

import asyncio
import json
import re

from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from claude_agent_sdk import HookMatcher, tool

from . import shell
from .chat_tools import SERVER, Fields, ToolResult

if TYPE_CHECKING:
    from collections.abc import Iterator

    from claude_agent_sdk import HookContext, HookInput, HookJSONOutput, SdkMcpTool

TOOL = f'mcp__{SERVER}__transcript'
MATCH_LIMIT = 20
CONTEXT_LIMIT = 10
# The characters of an entry that a result shows, around the first match in it.
TEXT_LIMIT = 2000


class TranscriptArgs(TypedDict):
    pattern: str
    context: NotRequired[int]


def _blocks(entry: dict) -> Iterator[tuple[str, str]]:
    '''The kind and the text of each block of a message in the transcript.'''
    match entry:
        case {'isMeta': True}:
            return
        case {
            'type': 'attachment',
            'attachment': {'type': 'hook_additional_context', 'content': [*texts]},
        }:
            # The messages that joined a turn after a tool call.
            for text in texts:
                yield 'prompt', text
            return
        case {
            'type': 'attachment',
            'attachment': {
                'type': 'hook_system_message',
                'content': str(text),
                'hookName': str(hook),
            },
        } if hook.endswith(f':{shell.TOOLS[0]}'):
            # The calls that a shell command made.
            yield 'tool_use', text
            return
        case {'type': 'user' | 'assistant' as role, 'message': {'content': content}}:
            pass
        case _:
            return
    kind = 'summary' if entry.get('isCompactSummary') else 'prompt' if role == 'user' else 'answer'
    for b in [{'type': 'text', 'text': content}] if isinstance(content, str) else content:
        match b:
            case {'type': 'text', 'text': str(text)}:
                yield kind, text
            case {'type': 'tool_use', 'name': str(name), 'input': args}:
                yield 'tool_use', f'{name} {json.dumps(args, ensure_ascii=False)}'
            case {'type': 'tool_result', 'content': str(text)}:
                yield 'tool_result', text
            case {'type': 'tool_result', 'content': list(parts)}:
                yield (
                    'tool_result',
                    '\n'.join(
                        p['text'] if p.get('type') == 'text' else f'[{p.get("type")}]'
                        for p in parts
                    ),
                )


def _cut(text: str, at: int) -> str:
    start = max(0, min(at - TEXT_LIMIT // 2, len(text) - TEXT_LIMIT))
    end = start + TEXT_LIMIT
    return f'{"…" if start else ""}{text[start:end]}{"…" if end < len(text) else ""}'


def search(path: Path, pattern: re.Pattern[str], context: int) -> list[Fields]:
    '''The entries that match `pattern`, each with `context` entries on either
    side, in their order, where `n` numbers every entry of the transcript.'''
    with open(path, encoding='utf-8') as f:
        entries = [b for line in f for b in _blocks(json.loads(line))]
    shown: dict[int, int] = {}
    matches = 0
    for n, (_, text) in enumerate(entries):
        if (m := pattern.search(text)) is None:
            continue
        shown[n] = m.start()
        for i in range(max(0, n - context), min(len(entries), n + context + 1)):
            shown.setdefault(i, 0)
        if (matches := matches + 1) == MATCH_LIMIT:
            break
    return [
        {'n': n, 'kind': entries[n][0], 'text': _cut(entries[n][1], at)}
        for n, at in sorted(shown.items())
    ]


class Transcript:
    '''The transcript of the session `session_id`. The CLI tells a hook the path
    of the transcript, so a hook records it before the tool runs, or before the
    shell command that calls the tool. A fork of the session reports the path of
    its own transcript, which the CLI keeps in the same directory, since every
    session of a working directory shares one.'''

    __slots__ = ('_name', '_path')

    def __init__(self, session_id: str):
        self._name = f'{session_id}.jsonl'
        self._path: Path | None = None

    def hook(self) -> HookMatcher:
        async def record(
            input: HookInput, _tool_use_id: str | None, _context: HookContext
        ) -> HookJSONOutput:
            self._path = Path(input['transcript_path']).with_name(self._name)
            return {}

        return HookMatcher(matcher='|'.join((TOOL, *shell.TOOLS)), hooks=[record])

    def tool(self) -> SdkMcpTool[TranscriptArgs]:
        @tool(
            'transcript',
            "Search this session's transcript, which keeps every prompt, answer, tool call "
            'and tool result, including what compaction left out of your context, for the '
            f'regular expression `pattern`. Return the first {MATCH_LIMIT} matching entries, '
            f'each with `context` entries on either side, 2 by default and at most '
            f'{CONTEXT_LIMIT}, where `n` numbers the entries and each text shows at most '
            f'{TEXT_LIMIT} characters around its first match.',
            TranscriptArgs,
        )
        async def transcript(args: TranscriptArgs) -> ToolResult:
            # The hook ran before this call, or before the shell command that makes it.
            assert self._path is not None
            try:
                pattern = re.compile(args['pattern'])
            except re.error as e:
                raise ValueError(f'Bad pattern: {e}') from None
            context = max(0, min(args.get('context', 2), CONTEXT_LIMIT))
            entries = await asyncio.to_thread(search, self._path, pattern, context)
            return {'content': [{'type': 'text', 'text': json.dumps(entries, ensure_ascii=False)}]}

        return transcript
