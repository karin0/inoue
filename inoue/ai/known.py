import json
import re

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import get_session_messages

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from claude_agent_sdk import SessionMessage

    from .mtproto import Fields

_CONTEXT = ('chat', 'bot')
QUOTE = re.compile(r'\s*\[\[reply_to:(\d+)\]\]\s*')
_ABSENT = object()


def head(text: str) -> str:
    '''The start of the message that the answer `text` goes out as. Telegram
    strips the text of a message, and the handle cuts a long answer to the limit
    of its message, which keeps the start of the answer.'''
    if m := QUOTE.match(text):
        text = text[m.end() :]
    return text.strip()[:256]


@dataclass(frozen=True, slots=True)
class Known:
    '''The messages of a chat that the context of a session holds, which a
    prompt or a tool result gives again by reference, and the fields of the
    prompts that a prompt leaves out while they stay the same.

    The session's transcript is the record of its context, and the SDK reads
    from it only what follows the last compaction, which replaces everything
    before it with a summary.'''

    # The text of each answer, and the id of the message it answered, or None
    # for an answer of a turn without a message.
    answers: Mapping[str, int | None]
    # The text, the media and the widget of each message by its id.
    messages: Mapping[int, tuple[object, object, object]]
    # The latest `chat` and `bot` of the prompts.
    context: Mapping[str, object]
    # The latest sender of a prompt's message.
    sender: object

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
        for m in get_session_messages(session_id, cwd):
            content = m.message['content']
            if m.type == 'assistant':
                for b in content:
                    if b['type'] == 'text' and answering:
                        answers[b['text']] = answered
                continue
            for o in _objects(content):
                if not isinstance(o, dict):
                    pass
                elif isinstance(prompt := o.get('message'), dict):
                    id = prompt.get('id')
                    answered = id if isinstance(id, int) else None
                    answering = answered is not None
                    context.update((k, o[k]) for k in _CONTEXT if k in o)
                    if 'from' in prompt:
                        sender = prompt['from']
                    # A message without its sender is still in full.
                    if answered is not None:
                        messages[answered] = _content(prompt)
                elif 'event' in o:
                    answering, answered = True, None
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

    def fold(self, m: Fields) -> Fields:
        '''`m` by reference when the context holds it, or else `m` itself.'''
        if self.is_answer(m):
            if (answered := self.answers[cast('str', m['text'])]) is None:
                return {'id': m['id']}
            return {'id': m['id'], 'answer_to': answered}
        if self.messages.get(cast('int', m['id'])) == _content(m):
            return {'id': m['id']}
        return m

    def is_answer(self, m: Fields) -> bool:
        return (
            isinstance(text := m.get('text'), str)
            and cast('Fields', m['from']).get('role') == 'bot'
            and text in self.answers
        )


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
    message as its prompt, as one of `gone` that it gives in full with the text
    there, or as an answer whose `head` is in `answers`. `answered` is the latest
    message that the session answered.

    The transcript keeps no turn from before the last compaction, whose summary
    may hold a message from before the first turn after it.'''
    compacted = bool(entries) and next(_objects(entries[0].message['content']), None) is None
    turns: list[tuple[int, int | None]] = []
    hit: int | None = None
    for i, m in enumerate(entries):
        content = m.message['content']
        if m.type == 'assistant':
            if any(b['type'] == 'text' and head(b['text']) in answers for b in content):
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
    if kept := [id for i, id in turns if i < start and id is not None]:
        latest = max(kept)
    elif not compacted:
        latest = None
    else:
        # The summary holds the messages before the first turn after it.
        latest = prompts[0] - 1 if prompts else answered
    return Rewind(entries[start - 1].uuid, latest)


def _after(answered: int | None) -> float:
    return float('inf') if answered is None else answered + 1
