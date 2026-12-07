import json
import os
import re

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from claude_agent_sdk import SessionMessage, get_session_messages, project_key_for_directory

from bot.text import rich_escape

from .chat_tools import SEND_TOOL, STICKERS_TOOL, Ref

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

    from .mtproto import Fields

_CONTEXT = ('chat', 'bot')
# The fields of a note beside the `sticker` of a media or of an entry of the
# stickers tool.
_NOTE = ('note', 'noted_at')
# The formatting that Claude means a text to have. Italics, lists, `__`, `==`
# and a `$` pair without LaTeX stay out, since plain texts write the same
# characters as factors, names, amounts and operators, and Telegram's parser
# would format them. A CommonMark parser takes as plain the bold that Claude
# often closes after a punctuation mark and before a letter, and two paths
# `~/a、~/b` as struck through.
_FORMATTED = re.compile(
    r'\*\*(?!\s)[^*\n]+(?<!\s)\*\*'
    r'|^[ \t]*(?:```|~~~)'
    r'|(?<!`)`[^`\n]+`(?!`)'
    r'|!?\[[^\]\n]+\]\([^)\s]+\)'
    r'|^#{1,6} \S'
    # The delimiter row of a table.
    r'|^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*\|'
    r'|~~(?!\s)[^~\n]+(?<!\s)~~'
    r'|\|\|(?!\s)[^|\n]+(?<!\s)\|\|'
    r'|^> ?\S'
    r'|\$\$'
    r'|(?<![\\$\w])\$(?!\s)[^$\n]*[\\^_{}][^$\n]*(?<!\s)\$',
    re.MULTILINE,
)
# A session whose system prompt asked it to start a formatted text with this
# mark writes it until its context is compacted or cleared, sometimes at the
# start of a later line, after a plain text.
MARKDOWN = '[[markdown]]'
_MARK = re.compile(r'\s*\[\[(?:reply_to:(\d+)|markdown)\]\]\s*')
_LATER_MARKDOWN = re.compile(r'^[ \t]*\[\[markdown\]\]\s*', re.MULTILINE)
_ABSENT = object()
# The CLI writes an error of the API, such as an overload, as an assistant
# message of this model, whose usage counts no tokens.
SYNTHETIC = '<synthetic>'


@dataclass(frozen=True, slots=True)
class Marked:
    '''A text that Claude wrote, without its marks.'''

    text: str
    # The message that `[[reply_to:<id>]]` replies to.
    quote: Ref | None
    # The markdown of the rich message that a formatted text goes out as.
    rich: str | None


def marked(text: str) -> Marked:
    quote, rich = None, False
    while m := _MARK.match(text):
        if m[1] is None:
            rich = True
        else:
            quote = Ref(int(m[1]))
        text = text[m.end() :]
    if rich or (m := _LATER_MARKDOWN.search(text)) is None:
        return Marked(text, quote, text if rich or _FORMATTED.search(text) else None)
    before, after = text[: m.start()].rstrip(), text[m.end() :]
    return Marked(
        '\n\n'.join(filter(None, (before, after))),
        quote,
        '\n\n'.join(filter(None, (rich_escape(before), after))),
    )


def _said(block: Mapping[str, object]) -> str | None:
    '''The text that a block of an assistant message sent to the chat, where
    the thinking with text goes out like a text.'''
    match block:
        case {'type': 'text', 'text': str(text)} | {'type': 'thinking', 'thinking': str(text)}:
            return text
    return None


# The length of the name of a project directory past which the name ends in
# a hash, which Claude Code computes otherwise than the SDK.
_PROJECT_CHARS = 200


def transcript_path(session_id: str, cwd: str) -> Path:
    '''The file where the CLI keeps the transcript of a session that runs in
    `cwd`, which a session lacks before its first turn.'''
    projects = Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path.home() / '.claude', 'projects')
    directory = projects / (key := project_key_for_directory(cwd))
    name = f'{session_id}.jsonl'
    # A long name shares the part before the hash with those of other
    # directories, so the session file tells them apart.
    if len(key) > _PROJECT_CHARS and not (directory / name).exists() and projects.is_dir():
        prefix = f'{key[:_PROJECT_CHARS]}-'
        directory = next(
            (d for d in projects.iterdir() if d.name.startswith(prefix) and (d / name).exists()),
            directory,
        )
    return directory / name


def _added(session_id: str, cwd: str) -> dict[str, list[SessionMessage]]:
    '''The context that the hooks of a session added, as user messages by the id
    of the message that each follows in the transcript.'''
    # The entry that each attachment follows, which may be another attachment.
    parents: dict[str, str | None] = {}
    texts: dict[str, list[str]] = {}
    try:
        with open(transcript_path(session_id, cwd), encoding='utf-8') as f:
            for line in f:
                if '"attachment"' not in line:
                    continue
                match json.loads(line):
                    case {'type': 'attachment', 'uuid': str(id), 'attachment': a} as entry:
                        parents[id] = entry.get('parentUuid')
                        match a:
                            case {'type': 'hook_additional_context', 'content': [*content]}:
                                texts[id] = content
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
    joined a turn, which follow here the tool result that they came after.
    The CLI writes an error of the API as a message of Claude that it leaves
    out of every later request, so the context lacks that message.'''
    added = _added(session_id, cwd)
    entries: list[SessionMessage] = []
    for m in get_session_messages(session_id, cwd):
        if m.type != 'assistant' or m.message['model'] != SYNTHETIC:
            entries.append(m)
        entries += added.get(m.uuid, ())
    return entries


@dataclass(frozen=True, slots=True)
class Known:
    '''The messages of a chat and the notes on stickers that the context of a
    session holds, which a prompt or a tool result gives again by reference,
    and the fields of the prompts that a prompt leaves out while they stay the
    same.'''

    # The id that the API gave each message of Claude with a text.
    answers: Collection[str]
    # The text, the media and the widget of each message by its id.
    messages: Mapping[int, tuple[object, object, object]]
    # The latest `chat` and `bot` of the prompts.
    context: Mapping[str, object]
    # The latest sender of a prompt's message.
    sender: object
    # Those of `answers` that follow the latest prompt.
    recent: Collection[str] = ()
    # The id of each chat message that an answer went out as.
    sent: Collection[int] = ()
    # Those of `sent` whose answers follow the latest prompt, in their order.
    told: Sequence[int] = ()
    # The fields of the latest note at each `<pack>/<number>` of a sticker,
    # which are empty when the sticker appeared without one.
    notes: Mapping[str, Fields] = field(default_factory=dict)
    # The data of the widget of each message that the send tool sent, by its
    # id, which is None for a message without a widget.
    sends: Mapping[int, object] = field(default_factory=dict)

    @classmethod
    def read(cls, session_id: str, cwd: str) -> Known:
        answers: list[str] = []
        recent: list[str] = []
        messages: dict[int, tuple[object, object, object]] = {}
        context: dict[str, object] = {}
        sender: object = None
        notes: dict[str, Fields] = {}
        # The text of each note that a call of the stickers tool wrote, by the
        # id of the call.
        written: dict[str, str] = {}

        def hold(o: Mapping[str, object], prompt: Mapping[str, object]):
            '''Records the prompt `o` about the message `prompt`.'''
            nonlocal sender
            context.update((k, o[k]) for k in _CONTEXT if k in o)
            if 'from' in prompt:
                sender = prompt['from']
            # A message without its sender is still in full, unlike one that
            # the prompt gives by reference.
            if isinstance(id := prompt.get('id'), int) and set(prompt) != {'id'}:
                messages[id] = _content(prompt)

        entries = read(session_id, cwd)
        for m in entries:
            content = m.message['content']
            if m.type == 'assistant':
                if any(_said(b) for b in content):
                    answers.append(m.message['id'])
                    recent.append(m.message['id'])
                written.update(_written(content))
                continue
            for o, prompted in _objects(content, written):
                o = _resolved(o, notes)
                if prompted and isinstance(o, dict):
                    recent.clear()
                    # Claude reads the events that joined a turn after its own.
                    for p in (o, *_joined(o)):
                        if isinstance(prompt := p.get('message'), dict):
                            hold(p, prompt)
                for id, text, media, widget in _messages(o):
                    messages[id] = (text, media, widget)
        sends = {id: data for _, id, data in _sends(entries)}
        return cls(answers, messages, context, sender, recent, notes=notes, sends=sends)

    def trim(self, prompt: Fields) -> Fields:
        '''`prompt` without the `chat`, `bot` and sender that the context holds,
        where only the sender `USER_ID` is left out, so that every other sender,
        such as a visitor, shows its `role` in each prompt.'''
        fields = {k: v for k, v in prompt.items() if k not in self.context or self.context[k] != v}
        message = cast('Fields', prompt['message'])
        # A message that the record lost has no sender.
        sender = message.get('from')
        if isinstance(sender, dict) and sender == self.sender and sender.get('role') == 'owner':
            message = {k: v for k, v in message.items() if k != 'from'}
        fields['message'] = message
        return fields

    def seen(self, prompt: Fields) -> Known:
        '''`self` once Claude has read `prompt`, the fields of a turn or of an
        event that joined one, after which the next event leaves out the
        `chat`, `bot` and sender of `prompt`.'''
        context = {**self.context, **{k: prompt[k] for k in _CONTEXT if k in prompt}}
        sender = self.sender
        if isinstance(message := prompt.get('message'), dict) and 'from' in message:
            sender = message['from']
        return replace(self, context=context, sender=sender)

    def posted(self, posts: Iterable[tuple[int, str]]) -> Known:
        '''`self` with the chat messages that its answers went out as, where
        `posts` gives the id of each with the id that the API gave the message
        of Claude that it holds.'''
        posts = sorted(posts)
        return replace(
            self,
            sent=frozenset(id for id, _ in posts),
            told=tuple(id for id, api_id in posts if api_id in self.recent),
        )

    def fold(self, m: Fields) -> Fields:
        '''`m` by reference when the context holds it, or else `m`, such as a
        message without an id, which the record lacks.'''
        if (id := m.get('id')) is not None and (
            id in self.sent
            or self.messages.get(cast('int', id)) == _content(m)
            or self.sends.get(cast('int', id), _ABSENT) == _data(m)
        ):
            return {'id': id}
        return m

    def unnoted[T](self, o: T) -> T:
        '''`o`, a prompt or a tool result that Claude reads whole, with each note
        on a sticker as `true` when it is the latest note at the same
        `<pack>/<number>` that the context holds or that `o` gives in full
        before it, which `_resolved` reverses.'''
        notes = dict(self.notes)

        def at(fields: Fields, address: str) -> Fields:
            note = {k: fields[k] for k in _NOTE if k in fields}
            if note and notes.get(address) == note:
                return {k: v for k, v in fields.items() if k not in _NOTE} | {'note': True}
            notes[address] = note
            return fields

        return cast('T', _stickers(o, at))

    def holds_note(self, address: str, note: Mapping[str, object]) -> bool:
        '''Whether `note` is the latest note at `address` that the context holds.'''
        return self.notes.get(address) == note

    def is_own(self, m: Fields) -> bool:
        '''Whether `m` is an answer of the session or a message that it sent
        with the send tool.'''
        return m['id'] in self.sent or m['id'] in self.sends


def _objects(
    content: str | list[dict], written: Mapping[str, str] | None = None
) -> Iterator[tuple[object, bool]]:
    '''The JSON values that inoue wrote in a user message of the transcript,
    and whether each is a prompt, which starts a turn or joins one, or else a
    tool result, which may hold any JSON. The result of a call that wrote a
    note gives the note in full, with its text from `written` by the id of the
    call, since Claude holds the text from its call.'''
    texts: list[tuple[str, bool, str | None]]
    if isinstance(content, str):
        texts = [(content, True, None)]
    else:
        texts = [(b['text'], True, None) for b in content if b['type'] == 'text']
        for b in content:
            if b['type'] == 'tool_result' and isinstance(c := b.get('content'), list):
                note = None if written is None else written.get(b['tool_use_id'])
                texts += ((x['text'], False, note) for x in c if x['type'] == 'text')
    for t, prompted, note in texts:
        try:
            o = json.loads(t)
        # The CLI's own texts, such as a summary of the context, are no JSON.
        except ValueError:
            continue
        match o:
            case {'sticker': str(), 'noted_at': str()} if note is not None:
                o = o | {'note': note}
        yield o, prompted


def _written(content: list[dict]) -> Iterator[tuple[str, str]]:
    '''The id of each call of the stickers tool in the assistant message
    `content` that writes a note, with the text of the note.'''
    for b in content:
        match b:
            case {
                'type': 'tool_use',
                'id': str(call),
                'name': name,
                'input': {'note': str(text)},
            } if name == STICKERS_TOOL and text:
                yield call, text


def _stickers(o: object, at: Callable[[Fields, str], Fields]) -> object:
    '''`o` with the fields of each sticker in it, a media or an entry of the
    listing of a pack, as `at` gives them with its `<pack>/<number>`, in the
    order that Claude reads `o`.'''
    match o:
        case {'pack': str(pack), 'stickers': [*stickers]}:
            return cast('Fields', o) | {
                'stickers': [
                    at(s, f'{pack}/{n}')
                    if isinstance(s, dict) and isinstance(n := s.get('number'), int)
                    else s
                    for s in stickers
                ]
            }
        case {'sticker': str(address)}:
            return at(cast('Fields', o), address)
        case dict():
            return {k: _stickers(v, at) for k, v in o.items()}
        case list():
            return [_stickers(v, at) for v in o]
        case _:
            return o


def _resolved(o: object, notes: dict[str, Fields]) -> object:
    '''`o` with each note on a sticker that it gives as `true` in full from
    `notes`, which then holds the latest note at each `<pack>/<number>`.'''

    def at(fields: Fields, address: str) -> Fields:
        note = {k: fields[k] for k in _NOTE if k in fields}
        if note.get('note') is True:
            return {k: v for k, v in fields.items() if k not in _NOTE} | notes.get(address, {})
        notes[address] = note
        return fields

    return _stickers(o, at)


def _joined(o: object) -> list[dict]:
    '''The events that a turn takes besides its own in `o`, or that joined it.'''
    match o:
        case {'joined': [*joined]}:
            return [j for j in joined if isinstance(j, dict)]
        case _:
            return []


def _message_id(o: Mapping[str, object]) -> int | None:
    '''The id of the message of the prompt or of the event `o`.'''
    match o:
        case {'message': {'id': int() as id}}:
            return id
        case _:
            return None


def _content(m: Mapping[str, object]) -> tuple[object, object, object]:
    '''The text, the media and the widget of the message `m`, whose text a
    forwarded message gives as `forwarded_text`, and a message of another agent
    as `note`.'''
    text = next((m[k] for k in ('text', 'forwarded_text', 'note') if k in m), None)
    return text, m.get('media'), m.get('widget')


def _data(fields: Mapping[str, object]) -> object:
    '''The data of the widget of a message or of a call of the send tool.'''
    match fields:
        case {'widget': {'data': data}}:
            return data
        case _:
            return None


def _sends(entries: Sequence[SessionMessage]) -> Iterator[tuple[int, int, object]]:
    '''The index of each entry with the result of a call of the send tool that
    sent a message, with the id of the message and the data of its widget.'''
    calls: dict[str, object] = {}
    for i, m in enumerate(entries):
        if isinstance(content := m.message['content'], str):
            continue
        for b in content:
            match b:
                case {'type': 'tool_use', 'id': str(call), 'name': name, 'input': args} if (
                    name == SEND_TOOL
                ):
                    calls[call] = _data(args)
                case {
                    'type': 'tool_result',
                    'tool_use_id': str(call),
                    'content': [{'type': 'text', 'text': str(text)}],
                } if call in calls:
                    try:
                        result = json.loads(text)
                    # The result of a failed call, or of a call that left no message.
                    except ValueError:
                        continue
                    if isinstance(id := result.get('id'), int):
                        yield i, id, calls[call]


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


def _holds(
    entries: Sequence[SessionMessage],
    gone: Mapping[int, object],
    answers: Mapping[int, str],
    answered: int | None,
) -> tuple[list[int], list[tuple[int, set[int]]], float]:
    '''The entries that start a turn, each entry that holds some of `gone` with
    them, and the message before which the summary of the last compaction may
    hold any message. A turn holds a message of `gone`, which maps each to its
    text, as its prompt, as one that joined it, as one that it gives in full
    with that text, as one that it sent with the send tool, or as an answer of
    a message of Claude whose id from the API `answers` maps it to. `answered`
    is the latest message that the session answered.

    The transcript keeps no turn from before the last compaction, whose summary
    may hold a message from before the first turn after it.'''
    by_answer: dict[str, set[int]] = {}
    for id, api_id in answers.items():
        by_answer.setdefault(api_id, set()).add(id)
    sent: dict[int, set[int]] = {}
    for i, id, _ in _sends(entries):
        sent.setdefault(i, set()).add(id)
    turns: list[int] = []
    prompts: list[int] = []
    hits: list[tuple[int, set[int]]] = []
    for i, m in enumerate(entries):
        held = sent.get(i, set()) & gone.keys()
        if m.type == 'assistant':
            held |= by_answer.get(m.message['id'], set())
        else:
            for o, prompted in _objects(m.message['content']):
                if prompted and isinstance(o, dict):
                    ids = [id for j in _joined(o) if (id := _message_id(j)) is not None]
                    # A system message after a tool result carries only `joined`.
                    if 'message' in o or 'event' in o:
                        turns.append(i)
                        if (id := _message_id(o)) is not None:
                            prompts.append(id)
                            ids.append(id)
                    held.update(id for id in ids if id in gone)
                held.update(id for id, text, *_ in _messages(o) if gone.get(id, _ABSENT) == text)
        if held:
            hits.append((i, held))
    compacted = bool(entries) and next(_objects(entries[0].message['content']), None) is None
    if not compacted:
        summary = float('-inf')
    elif prompts:
        summary = prompts[0]
    else:
        summary = float('inf') if answered is None else answered + 1
    return turns, hits, summary


def rewind_point(
    entries: Sequence[SessionMessage],
    first: int,
    gone: Mapping[int, object],
    answers: Mapping[int, str],
    answered: int | None,
) -> str | None:
    '''The last entry that the context keeps once it loses the earliest turn of
    `entries` that holds one of `gone`, the messages from `first` on, or None
    when no turn holds one, with `gone`, `answers` and `answered` as `_holds`
    takes them.'''
    turns, hits, summary = _holds(entries, gone, answers, answered)
    if first < summary:
        raise ValueError(f'Message {first} may lie in the context before its last compaction.')
    if not hits:
        return None
    hit = hits[0][0]
    start = next((i for i in reversed(turns) if i <= hit), 0)
    if start == 0:
        raise ValueError(f'The context holds nothing before message {first}.')
    return entries[start - 1].uuid


def held(
    entries: Sequence[SessionMessage],
    gone: Mapping[int, object],
    answers: Mapping[int, str],
    answered: int | None,
) -> set[int]:
    '''The messages of `gone` that the context of `entries` holds or that the
    summary of its last compaction may hold, with `gone`, `answers` and
    `answered` as `_holds` takes them.'''
    _, hits, summary = _holds(entries, gone, answers, answered)
    return {id for _, ids in hits for id in ids} | {id for id in gone if id < summary}
