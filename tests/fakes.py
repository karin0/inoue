import asyncio
import gzip
import itertools
import json
import os
import re
import uuid

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

from PIL import ImageColor
from telegram import Message
from telegram.constants import MessageAttachmentType, MessageType

from bot import EditHandle, Responder, env
from inoue.ai.chat_tools import SEND_TOOL
from inoue.ctx import Sender, use_context
from inoue.env import USER_ID
from inoue.render_bridge import Bridge
from inoue.render_context import OverriddenDict
from inoue.render_ctx import RenderContext
from render_core import Value

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from bot import MediaPayload, RichBlocks
    from inoue.render_ctx import MessageSpec, UpdateCallback

type Sent = tuple[str | None, str | None, Any]

# The ids leave room for the messages that a test puts between two of them.
_message_ids = itertools.count(10, 10)


class FakeEditHandle(EditHandle):
    '''Records each edit in `edits`, the media of an edit that has one in
    `media`, and whether the reply was deleted in `deleted`, returns `message`
    as the message it sent, and asks for `secs` between two edits.'''

    __slots__ = ('_key', '_responder', 'edits', 'media', 'rich', 'deleted', 'message', 'secs')

    def __init__(self, key: str, responder: Responder | None) -> None:
        self._key = key
        self._responder = responder
        self.edits: list[Sent] = []
        self.media: list[MediaPayload] = []
        self.rich: list[tuple[str, bool]] = []
        self.deleted = False
        self.message: Message | None = None
        self.secs: float = 0

    async def edit(
        self,
        text=None,
        parse_mode=None,
        reply_markup=None,
        media=None,
        disable_web_page_preview=None,
        allow_not_modified=False,
    ) -> bool:
        self.edits.append((text, parse_mode, reply_markup))
        if media is not None:
            self.media.append(media)
        return True

    async def edit_text(
        self, text, parse_mode=None, reply_markup=None, *, disable_web_page_preview=None
    ) -> bool:
        return await self.edit(text, parse_mode, reply_markup)

    async def edit_reply_markup(self, reply_markup=None) -> bool:
        return await self.edit(reply_markup=reply_markup)

    def takes_rich(self) -> bool:
        return True

    async def edit_rich(self, text: str, *, html: bool = False):
        self.rich.append((text, html))

    async def delete(self) -> bool:
        self.deleted = True
        return True

    def get_message_key(self) -> str:
        return self._key

    def edit_secs(self) -> float:
        return self.secs

    def get_message(self) -> Message | None:
        return self.message

    def get_message_id(self) -> int | None:
        return None if self.message is None else self.message.message_id

    def as_responder(self) -> Responder | None:
        return self._responder


def blank(msg: MagicMock):
    '''Leaves the mocked `msg` without content and outside an album, where its
    `effective_attachment` follows the attributes that a test sets.'''
    for t in MessageType:
        setattr(msg, t, None)
    msg.photo = ()
    msg.caption = msg.media_group_id = None
    msg.api_kwargs = {}
    # A mock's class belongs to that mock alone.
    type(msg).effective_attachment = property(
        lambda m: next((v for t in MessageAttachmentType if (v := getattr(m, t))), None)
    )


class FakeResponder(Responder):
    '''Records every reply in `replies`, its `quote` in `quotes`, and its text or
        its media in `output`, and answers each one with `handle`, a handle on the
        message this responder wraps. A reply takes media while `takes` holds, and
    records each rich message in `rich`, which is None when replies cannot be rich,
    each rich message of blocks in `blocks`, which is None when replies cannot take blocks,
    and each widget in `widgets` as its html, its data and whether it allows
    queries, which is None when replies cannot be widgets.'''

    __slots__ = (
        '_msg',
        'replies',
        'quotes',
        'output',
        'handle',
        'takes',
        'rich',
        'blocks',
        'dice',
        'widgets',
    )

    def __init__(self, text: str = '', *, message_id: int | None = None):
        super().__init__()
        self._msg = msg = MagicMock(name='message', spec=Message)
        blank(msg)
        msg.chat_id = 0
        msg.message_id = next(_message_ids) if message_id is None else message_id
        msg.message_thread_id = None
        msg.text = text
        msg.edit_date = None
        msg.reply_to_message = None
        msg.forum_topic_created = None
        msg.sender_chat = None
        msg.guest_query_id = None
        msg.from_user.id = USER_ID
        self.replies: list[Sent] = []
        self.quotes: list[int | None] = []
        self.output: list[str | MediaPayload | None] = []
        self.handle = FakeEditHandle(self.get_message_key(), self)
        self.takes = True
        self.rich: list[str] | None = []
        self.blocks: list[RichBlocks] | None = []
        self.dice: list[str] | None = []
        self.widgets: list[tuple[str, str | None, str | None, bool]] | None = None

    async def reply(
        self,
        text=None,
        parse_mode=None,
        reply_markup=None,
        *,
        cached=False,
        media=None,
        disable_web_page_preview=None,
        allow_not_modified=False,
        quote=None,
    ) -> FakeEditHandle:
        if not self._try_capture(text, parse_mode):
            self.replies.append((text, parse_mode, reply_markup))
            self.quotes.append(quote)
            self.output.append(text if media is None else media)
        return self.handle

    def takes_media(self, media) -> bool:
        return self.takes

    def takes_rich(self) -> bool:
        return self.rich is not None

    async def reply_rich(self, text: str, *, html: bool = False, quote=None) -> FakeEditHandle:
        assert self.rich is not None
        self.rich.append(text)
        self.quotes.append(quote)
        self.handle.rich.append((text, html))
        return self.handle

    def takes_rich_blocks(self) -> bool:
        return self.blocks is not None

    async def reply_rich_blocks(self, blocks: RichBlocks, *, quote=None) -> FakeEditHandle:
        assert self.blocks is not None
        self.blocks.append(blocks)
        self.quotes.append(quote)
        return self.handle

    def takes_dice(self) -> bool:
        return self.dice is not None

    async def reply_dice(self, emoji: str) -> FakeEditHandle:
        assert self.dice is not None
        self.dice.append(emoji)
        return self.handle

    def takes_widget(self) -> bool:
        return self.widgets is not None

    async def reply_widget(
        self, html: str, data: str | None, caption: str | None, *, allow_queries: bool
    ) -> FakeEditHandle:
        assert self.widgets is not None
        self.widgets.append((html, data, caption, allow_queries))
        return self.handle

    def reply_copy(self, from_chat_id: int, message_id: int):
        raise NotImplementedError

    def reply_forward(self, from_chat_id: int, message_id: int):
        raise NotImplementedError

    async def reply_chat_action(self, action) -> bool:
        return True

    def get_message(self) -> Message:
        return self._msg

    def get_message_key(self) -> str:
        return env.driver.message_key(self._msg.chat_id, self._msg.message_id)


def make_data(data: dict[str, Value] | None = None) -> OverriddenDict:
    return OverriddenDict(data or {}, {})


def make_ctx(
    data: OverriddenDict | None = None,
    *,
    sender: Sender | None = None,
    doc_id: int | None = None,
    responder: FakeResponder | None = None,
) -> tuple[RenderContext, list[MessageSpec]]:
    '''A render context, editable through `responder` when one is given. The
    list collects every message spec the context sends through its update
    callback.'''
    seen: list[MessageSpec] = []
    update_callback: UpdateCallback | None = None
    if responder is not None:
        handle = responder.handle

        async def callback(spec: MessageSpec) -> FakeEditHandle:
            seen.append(spec)
            return handle

        update_callback = callback

    with use_context(MagicMock(name='update'), None, sender):
        ctx = RenderContext(
            make_data() if data is None else data,
            doc_id=doc_id,
            path='`x' if responder is not None else None,
            update_callback=update_callback,
            responder=responder,
        )
    return ctx, seen


def bridge_of(ctx: RenderContext) -> Bridge:
    bridge = ctx.data['os']
    assert isinstance(bridge, Bridge)
    return bridge


HOST = Sender(id=USER_ID, name='host', is_visitor=False)
VISITOR = Sender(id=USER_ID + 1, name='visitor', is_visitor=True)


async def settle() -> None:
    '''Run the loop until every task besides the caller has finished and the
    done callbacks of the last ones, which run a loop iteration later, have run
    too.'''
    idle = False
    while True:
        await asyncio.sleep(0)
        if tasks := asyncio.all_tasks() - {asyncio.current_task()}:
            idle = False
            _, pending = await asyncio.wait(tasks, timeout=5)
            assert not pending, pending
        elif idle:
            return
        else:
            idle = True


COMPACT = ('compact', None)


def transcript(config_dir: Path, cwd: str, session_id: str, *entries: tuple[str, object]):
    '''Writes the transcript of a session in `cwd` the way the CLI does under
    `config_dir`, where `CLAUDE_CONFIG_DIR` points. Each entry is a `user` or
    an `assistant` message with its content, or with a mapping of its fields
    besides the role, where an assistant message has an `id` from the API and a
    `model`,
    `COMPACT`, which starts a new context with a summary as
    a compaction does, `added` with the context that a hook added after the
    entry before it, or `called` with the calls that the hook of the shell tool
    reported after it.'''
    project = config_dir / 'projects' / re.sub(r'[^a-zA-Z0-9]', '-', os.path.realpath(cwd))
    project.mkdir(parents=True, exist_ok=True)
    lines: list[dict[str, object]] = []
    parent: str | None = None
    for kind, content in entries:
        if kind == 'compact':
            boundary = str(uuid.uuid4())
            lines.append(
                {
                    'type': 'system',
                    'subtype': 'compact_boundary',
                    'uuid': boundary,
                    'parentUuid': None,
                    'logicalParentUuid': parent,
                }
            )
            lines.append(
                {
                    'type': 'user',
                    'uuid': (parent := str(uuid.uuid4())),
                    'parentUuid': boundary,
                    'isCompactSummary': True,
                    'message': {'role': 'user', 'content': 'This session is being continued.'},
                }
            )
            continue
        if kind == 'called':
            lines.append(
                {
                    'type': 'attachment',
                    'uuid': (u := str(uuid.uuid4())),
                    'parentUuid': parent,
                    'sessionId': session_id,
                    'attachment': {
                        'type': 'hook_system_message',
                        'content': content,
                        'hookName': 'PostToolUse:mcp__host__shell',
                        'hookEvent': 'PostToolUse',
                    },
                }
            )
            parent = u
            continue
        if kind == 'added':
            lines.append(
                {
                    'type': 'attachment',
                    'uuid': (u := str(uuid.uuid4())),
                    'parentUuid': parent,
                    'sessionId': session_id,
                    'attachment': {'type': 'hook_additional_context', 'content': [content]},
                }
            )
            parent = u
            continue
        lines.append(
            {
                'type': kind,
                'uuid': (u := str(uuid.uuid4())),
                'parentUuid': parent,
                'sessionId': session_id,
                'message': {
                    'role': kind,
                    **({'id': f'msg_{u}', 'model': 'claude-test'} if kind == 'assistant' else {}),
                    **(content if isinstance(content, dict) else {'content': content}),
                },
            }
        )
        parent = u
    (project / f'{session_id}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))


def send_call(
    call: str, args: Mapping[str, object], id: int, **fields: object
) -> tuple[tuple[str, object], ...]:
    '''The entries of a transcript where a call `call` of the send tool with
    `args` sent the message `id`, whose result gives `fields` beside the id.'''
    use = {'type': 'tool_use', 'id': call, 'name': SEND_TOOL, 'input': args}
    text = {'type': 'text', 'text': json.dumps({'id': id, **fields})}
    result = {'type': 'tool_result', 'tool_use_id': call, 'content': [text]}
    return ('assistant', [use]), ('user', [result])


def tgs(*colors: str) -> bytes:
    '''An animated sticker file at 10 frames per second that fills its 32 pixels
    with each color of `colors` for a second.'''
    transform = {
        k: {'a': 0, 'k': v}
        for k, v in (('o', 100), ('r', 0), ('p', [0, 0]), ('a', [0, 0]), ('s', [100, 100]))
    }
    keys = [
        {'t': 10 * i, 's': [c / 255 for c in ImageColor.getrgb(color)] + [1], 'h': 1}
        for i, color in enumerate(colors)
    ]
    shapes = [
        {
            'ty': 'rc',
            'p': {'a': 0, 'k': [16, 16]},
            's': {'a': 0, 'k': [32, 32]},
            'r': {'a': 0, 'k': 0},
        },
        {'ty': 'fl', 'o': {'a': 0, 'k': 100}, 'c': {'a': 1, 'k': keys}},
    ]
    end = 10 * len(colors)
    layer = {'ty': 4, 'ind': 1, 'ip': 0, 'op': end, 'st': 0, 'ks': transform, 'shapes': shapes}
    animation = {'v': '5.5.2', 'fr': 10, 'ip': 0, 'op': end, 'w': 32, 'h': 32, 'layers': [layer]}
    return gzip.compress(json.dumps(animation).encode())
