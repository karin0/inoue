import json
import os
import re

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import SessionMessage, get_session_messages, project_key_for_directory

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from .mtproto import Fields

_CONTEXT = ('chat', 'bot')
MARKDOWN = '[[markdown]]'
_MARK = re.compile(r'\s*\[\[(?:reply_to:(\d+)|markdown)\]\]\s*')
_ABSENT = object()


@dataclass(frozen=True, slots=True)
class Marked:
    '''A text that Claude wrote, after the marks that start it.'''

    text: str
    # The message that `[[reply_to:<id>]]` replies to.
    quote: int | None
    # Whether `[[markdown]]` makes the text a rich message.
    rich: bool


def marked(text: str) -> Marked:
    quote, rich = None, False
    while m := _MARK.match(text):
        if m[1] is None:
            rich = True
        else:
            quote = int(m[1])
        text = text[m.end() :]
    return Marked(text, quote, rich)


def head(text: str) -> str:
    '''The start of the message that the answer `text` goes out as. Telegram
    strips the text of a message, and the handle cuts a long answer to the limit
    of its message, which keeps the start of the answer.'''
    return marked(text).text.strip()[:256]


def _said(block: Mapping[str, object]) -> str | None:
    '''The text that a block of an assistant message sent to the chat, where
    the thinking with text goes out like a text.'''
    match block:
        case {'type': 'text', 'text': str(text)} | {'type': 'thinking', 'thinking': str(text)}:
            return text
    return None


def _added(session_id: str, cwd: str) -> dict[str, list[SessionMessage]]:
    '''The context that the hooks of a session added, as user messages by the id
    of the message that each follows in the transcript.'''
    home = os.environ.get('CLAUDE_CONFIG_DIR') or Path.home() / '.claude'
    path = Path(home, 'projects', project_key_for_directory(cwd), f'{session_id}.jsonl')
    # The entry that each attachment follows, which may be another attachment.
    parents: dict[str, str | None] = {}
    texts: dict[str, list[str]] = {}
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                if '"attachment"' not in line:
                    continue
                match json.loads(line):
                    case {'type': 'attachment', 'uuid': str(id), 'attachment': a} as entry:
                        parents[id] = entry.get('parentUuid')
                        match a:
                            case {'type': 'hook_additional_context', 'content': [*content]}:
                                texts[id] = content
    # A session has no transcript before its first turn.
    except FileNotFoundError:
        return {}
    added: dict[str, list[SessionMessage]] = {}
    for id, content in texts.items():
        parent = parents[id]
        while parent in parents:
            parent = parents[parent]
        if parent is not None:
            blocks = [{'type': 'text', 'text': t} for t in content]
            added.setdefault(parent, []).append(
                SessionMessage('user', id, session_id, {'role': 'user', 'content': blocks})
            )
    return added


def read(session_id: str, cwd: str) -> list[SessionMessage]:
    '''The messages of the context of a session, which its transcript records.
    The SDK reads from it only what follows the last compaction, which replaces
    everything before it with a summary, and leaves out the messages that
    joined a turn, which follow here the tool result that they came after.'''
    added = _added(session_id, cwd)
    return [x for m in get_session_messages(session_id, cwd) for x in (m, *added.get(m.uuid, ()))]


@dataclass(frozen=True, slots=True)
class Known:
    '''The messages of a chat that the context of a session holds, which a
    prompt or a tool result gives again by reference, and the fields of the
    prompts that a prompt leaves out while they stay the same.'''

    # The text of each answer, and the id of the message it answered, or None
    # for an answer of a turn without a message.
    answers: Mapping[str, int | None]
    # The text, the media and the widget of each message by its id.
    messages: Mapping[int, tuple[object, object, object]]
    # The latest `chat` and `bot` of the prompts.
    context: Mapping[str, object]
    # The latest sender of a prompt's message.
    sender: object
    # The id of each rich message that an answer went out as, and the id of the
    # message it answered.
    rich: Mapping[int, int | None] = field(default_factory=dict)

    @classmethod
    def read(cls, session_id: str, cwd: str) -> Known:
        answers: dict[str, int | None] = {}
        messages: dict[int, tuple[object, object, object]] = {}
        context: dict[str, object] = {}
        sender: object = None
        # Whether the texts of the latest turn are answers, which the turns of
        # earlier versions, whose prompts name no id, leave unknown.
        answering = False
        # The message that the latest turn answered, if any.
        answered: int | None = None

        def hold(o: Mapping[str, object], prompt: Mapping[str, object]) -> int | None:
            '''Records the prompt `o` about the message `prompt`, and returns the
            id of that message.'''
            nonlocal sender
            context.update((k, o[k]) for k in _CONTEXT if k in o)
            if 'from' in prompt:
                sender = prompt['from']
            if not isinstance(id := prompt.get('id'), int):
                return None
            # A message without its sender is still in full.
            messages[id] = _content(prompt)
            return id

        for m in read(session_id, cwd):
            content = m.message['content']
            if m.type == 'assistant':
                if answering:
                    answers.update((text, answered) for b in content if (text := _said(b)))
                continue
            for o in _objects(content):
                if not isinstance(o, dict):
                    pass
                elif isinstance(prompt := o.get('message'), dict):
                    answered = hold(o, prompt)
                    answering = answered is not None
                elif 'event' in o:
                    answering, answered = True, None
                else:
                    # The texts of the turn reply to its own message.
                    for j in _joined(o):
                        hold(j, j['message'])
                for id, text, media, widget in _messages(o):
                    messages[id] = (text, media, widget)
        return cls(answers, messages, context, sender)

    def trim(self, prompt: Fields) -> Fields:
        '''`prompt` without the `chat`, `bot` and sender that the context holds.'''
        fields = {k: v for k, v in prompt.items() if k not in self.context or self.context[k] != v}
        message = cast('Fields', prompt['message'])
        if message['from'] == self.sender:
            fields['message'] = {k: v for k, v in message.items() if k != 'from'}
        return fields

    def sent(self, id_of: Callable[[str], int | None]) -> Known:
        '''`self` with the rich messages that its answers went out as, where
        `id_of` gives the id of the message of an answer.'''
        return replace(
            self,
            rich={
                id: answered
                for text, answered in self.answers.items()
                if marked(text).rich and (id := id_of(text)) is not None
            },
        )

    def fold(self, m: Fields) -> Fields:
        '''`m` by reference when the context holds it, or else `m` itself.'''
        if self.is_answer(m):
            answered = (
                self.rich[cast('int', m['id'])]
                if 'rich' in m
                else self.answers[cast('str', m['text'])]
            )
            if answered is None:
                return {'id': m['id']}
            return {'id': m['id'], 'answer_to': answered}
        if self.messages.get(cast('int', m['id'])) == _content(m):
            return {'id': m['id']}
        return m

    def is_answer(self, m: Fields) -> bool:
        held = (
            m['id'] in self.rich
            if 'rich' in m
            else isinstance(text := m.get('text'), str) and text in self.answers
        )
        return held and cast('Fields', m['from']).get('role') == 'bot'

    def is_own(self, m: Fields) -> bool:
        '''Whether `m` is an answer of the session or a message that it sent,
        which the context holds since the send tool described it. A text of
        another agent that the bot posted has an `agent`.'''
        if self.is_answer(m):
            return True
        if m['id'] not in self.messages:
            return False
        sender = cast('Fields', m['from'])
        return sender.get('role') == 'bot' and 'agent' not in sender


def _objects(content: str | list[dict]) -> Iterator[object]:
    '''The JSON values of the prompts and the tool results that inoue wrote in
    a user message of the transcript.'''
    if isinstance(content, str):
        texts = [content]
    else:
        texts = [b['text'] for b in content if b['type'] == 'text']
        for b in content:
            if b['type'] == 'tool_result' and isinstance(c := b.get('content'), list):
                texts += (x['text'] for x in c if x['type'] == 'text')
    for t in texts:
        try:
            o = json.loads(t)
        # The CLI's own texts, such as a summary of the context, are no JSON.
        except ValueError:
            continue
        yield o


def _joined(o: object) -> list[dict]:
    '''The prompts of the messages that joined a turn in `o`.'''
    match o:
        case {'joined': [*joined]}:
            return joined
        case _:
            return []


def _content(m: Mapping[str, object]) -> tuple[object, object, object]:
    '''The text, the media and the widget of the message `m`, whose text a
    forwarded message gives as `forwarded_text`, and a message of another agent
    as `note`.'''
    text = next((m[k] for k in ('text', 'forwarded_text', 'note') if k in m), None)
    return text, m.get('media'), m.get('widget')


def _messages(o: object) -> Iterator[tuple[int, object, object, object]]:
    '''The id, the text, the media and the widget of each message that `o`
    describes in full, which names its sender.'''
    if isinstance(o, dict):
        if isinstance(id := o.get('id'), int) and 'from' in o:
            yield id, *_content(o)
        for v in o.values():
            yield from _messages(v)
    elif isinstance(o, list):
        for v in o:
            yield from _messages(v)


@dataclass(frozen=True, slots=True)
class Rewind:
    '''The point of a transcript that a session rewinds to.'''

    # The last entry that the context keeps.
    entry: str
    # The latest message that the turns before `entry` answered.
    answered: int | None


def rewind_point(
    entries: Sequence[SessionMessage],
    first: int,
    gone: Mapping[int, object],
    answers: Collection[str],
    answered: int | None,
) -> Rewind | None:
    '''The point right before the earliest turn of `entries` that holds one of
    the messages from `first` on, or None when no turn holds one. A turn holds a
    message as its prompt, as one that joined it, as one of `gone` that it gives
    in full with the text there, or as an answer whose `head` is in `answers`.
    `answered` is the latest message that the session answered.

    The transcript keeps no turn from before the last compaction, whose summary
    may hold a message from before the first turn after it.'''
    compacted = bool(entries) and next(_objects(entries[0].message['content']), None) is None
    turns: list[tuple[int, int | None]] = []
    # The messages that joined the turns.
    joined: list[tuple[int, int]] = []
    hit: int | None = None
    for i, m in enumerate(entries):
        content = m.message['content']
        if m.type == 'assistant':
            if any((text := _said(b)) and head(text) in answers for b in content):
                hit = i
        else:
            for o in _objects(content):
                match o:
                    case {'message': {'id': int() as id}}:
                        turns.append((i, id))
                        if id >= first:
                            hit = i
                    case {'message': dict()} | {'event': _}:
                        turns.append((i, None))
                    case _:
                        joined += ((i, j['message']['id']) for j in _joined(o))
                        if any(id >= first for _, id in joined):
                            hit = i
                if any(gone.get(id, _ABSENT) == text for id, text, *_ in _messages(o)):
                    hit = i
        if hit is not None:
            break
    prompts = [id for _, id in turns if id is not None]
    if compacted and first < (prompts[0] if prompts else _after(answered)):
        raise ValueError(f'Message {first} may lie in the context before its last compaction.')
    if hit is None:
        return None
    start = next((i for i, _ in reversed(turns) if i <= hit), 0)
    if start == 0:
        raise ValueError(f'The context holds nothing before message {first}.')
    if kept := [id for i, id in (*turns, *joined) if i < start and id is not None]:
        latest = max(kept)
    elif not compacted:
        latest = None
    else:
        # The summary holds the messages before the first turn after it.
        latest = prompts[0] - 1 if prompts else answered
    return Rewind(entries[start - 1].uuid, latest)


def _after(answered: int | None) -> float:
    return float('inf') if answered is None else answered + 1
