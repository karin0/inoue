import json

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import get_session_messages

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from .mtproto import Fields


@dataclass(frozen=True, slots=True)
class Known:
    '''The messages of a chat that the context of a session holds, which a
    prompt or a tool result gives again by reference.

    The session's transcript is the record of its context, and the SDK reads
    from it only what follows the last compaction, which replaces everything
    before it with a summary.'''

    # The text of each answer, and the id of the message it answered.
    answers: Mapping[str, int]
    # The text and the media of each message by its id.
    messages: Mapping[int, tuple[object, object]]

    @classmethod
    def read(cls, session_id: str, cwd: str) -> Known:
        answers: dict[str, int] = {}
        messages: dict[int, tuple[object, object]] = {}
        answered: object = None
        for m in get_session_messages(session_id, cwd):
            content = m.message['content']
            if m.type == 'assistant':
                for b in content:
                    if b['type'] == 'text' and isinstance(answered, int):
                        answers[b['text']] = answered
                continue
            for o in _objects(content):
                if isinstance(o, dict) and isinstance(prompt := o.get('message'), dict):
                    # The prompts of earlier versions name no id.
                    answered = prompt.get('id')
                for id, text, media in _messages(o):
                    messages[id] = (text, media)
        return cls(answers, messages)

    def fold(self, m: Fields) -> Fields:
        '''`m` by reference when the context holds it, or else `m` itself.'''
        text = m.get('text')
        if (
            isinstance(text, str)
            and cast('Fields', m['from']).get('role') == 'bot'
            and (answered := self.answers.get(text)) is not None
        ):
            return {'id': m['id'], 'answer_to': answered}
        if self.messages.get(cast('int', m['id'])) == (text, m.get('media')):
            return {'id': m['id']}
        return m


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
