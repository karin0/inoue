import json

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import get_session_messages

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from .mtproto import Fields

_CONTEXT = ('chat', 'bot')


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
    # The text and the media of each message by its id.
    messages: Mapping[int, tuple[object, object]]
    # The latest `chat` and `bot` of the prompts.
    context: Mapping[str, object]
    # The latest sender of a prompt's message.
    sender: object

    @classmethod
    def read(cls, session_id: str, cwd: str) -> Known:
        answers: dict[str, int | None] = {}
        messages: dict[int, tuple[object, object]] = {}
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
                        messages[answered] = (prompt.get('text'), prompt.get('media'))
                elif 'event' in o:
                    answering, answered = True, None
                for id, text, media in _messages(o):
                    messages[id] = (text, media)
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
        text = m.get('text')
        if self.is_answer(m):
            if (answered := self.answers[cast('str', text)]) is None:
                return {'id': m['id']}
            return {'id': m['id'], 'answer_to': answered}
        if self.messages.get(cast('int', m['id'])) == (text, m.get('media')):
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


def _messages(o: object) -> Iterator[tuple[int, object, object]]:
    '''The id, the text and the media of each message that `o` describes in
    full, which names its sender.'''
    if isinstance(o, dict):
        if isinstance(id := o.get('id'), int) and 'from' in o:
            yield id, o.get('text'), o.get('media')
        for v in o.values():
            yield from _messages(v)
    elif isinstance(o, list):
        for v in o:
            yield from _messages(v)
