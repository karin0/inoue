# The Telegram layer

This package talks to Telegram and knows nothing about this particular bot. A
command function takes a `Responder` and uses no chat id, message id or API
method, which is what lets the same function serve a person typing in a
chat, a document calling it through `Bridge.exec`, a button on an inline message
and a guest.

A command's output is described by three abstractions. `Responder` is where the
output goes. `EditHandle` is the position in that output being written.
`MediaPayload` is what the output is made of and where its bytes currently live.

A `Responder` is this project's file descriptor. `get_text` and `set_text` read
and rewrite argv, `reply` writes stdout and `capture` redirects it, so
`reroute_cmd` runs a command from a document by rewriting the text and calling
the route that `get_route` of `bot/dispatch.py` finds for it under `capture`.

## Stops

`bot/signals.py` takes SIGINT and SIGTERM over from the application. The first
one calls `Driver.drain`, which starts no work from then on and returns once the
work that runs has ended, and only then stops the application, which stops
receiving updates. The work that runs may wait for an update, such as the answer
of another bot, and the driver may keep the work that an update starts meanwhile
for its next start, so updates keep arriving while it drains. `README.md` tells
what this asks of a service manager.

## Output mechanisms

Telegram offers three output mechanisms, and they differ on two axes.

| Mechanism | Writes | Address |
| --- | --- | --- |
| `send_message` and the `send_*` media methods | many, each a new message | learned after the first write, from the response |
| the `edit_message_*` methods with an `inline_message_id` | many, always the same slot | given before the first write |
| `answer_guest_query` | exactly one | none until the answer returns one |

Each implementation reconciles one mechanism with the single `reply()` call that
commands are written against.

`MessageResponder` sends, then records where it sent. `InlineResponder` keeps
every reply of the exchange in `_fragments` and hands the whole output to its
`_emitter` after each reply, since an inline message is one slot that cannot be
appended to. `InlineEmitter` holds the address and re-edits that slot.
`GuestEmitter` answers the guest query with the output so far.

## Guest exchanges

`GuestEmitter.emit` ends by replacing itself with an `InlineEmitter` that holds
the `inline_message_id` of its answer.

A guest exchange starts with no address, answers once, receives an
`inline_message_id` from that answer, and is editable from then on. The guest
case is the first state of the inline case.

This is why the two distinctions are drawn differently. Ordinary against inline
is fixed for the whole exchange and `Responder.create` decides it from the
update's shape, so it is a subtype. Guest against inline changes during the
exchange, so it is the `_emitter` field.

Media that has no `InputMedia` type can only reach an inline message through
that first answer, because every later write is an edit, and a reply that
brings one later raises `TypeError`. A voice message is the
case that matters, so the code that produces one has to hold the guest answer
back until the media exists. While `can_defer()` holds, it runs the work under
`defer_until`, which buffers every emission and emits once when the work
returns.

## Editing a previous reply

A reply made with `cached=True`, which `reply_cached` passes, stores the reply's
message id under a key that identifies the *incoming* message. When the user
edits their command, the update arrives again, the same key is computed, and the
stored message is edited in place. The mapping lives in the KV table, so it
survives a restart.

A reply whose media has no `InputMedia` type, such as a voice message, always
starts a new message, since no edit can carry it.

## Edit handles

A `Responder` is created per update and is meaningless once the update is
handled. A background task started during that update keeps writing long
afterwards, which is what `examples/redirect_hook.m` does when it chains
`edit_message(...).then(w)`. The position being written has to outlive the
responder, so it is a separate object that the caller keeps.

`InlineFragmentHandle` holds a responder and an index into `_fragments`, so a
handle can refer to a position in output that has not been sent yet. Editing it
rewrites one fragment and re-emits the whole message. This keeps the
reply-then-edit contract true where the API allows one answer.

`EditHandle.as_responder` converts back, so that output can become the
destination of the next output. `RenderContext._reply_to_rs` is the only caller:
a document that sends a new message must attach it to the message the document
rendered, because replying through the original responder would overwrite that
rendered output when the update is a callback on an inline message. A handle
that carries no `Message` converts to `None`, and the caller falls back.

`Progress` is the status of a long task such as a download. It replies once,
edits that reply to the latest status at the pace of `edit_secs`, and at the end
edits the result of the task into the same reply. A guest exchange so spends its
one answer on the status as soon as the task starts, and the media arrives as an
edit. A media without an `InputMedia` type becomes a reply of its own, which a
guest exchange cannot take after its answer, so the code that produces a voice
defers the answer as above.

## Media kinds

Where implementations differ in capability, the caller asks before acting, as
with `can_defer()` above, `payload_has_input` for media, `takes_media` for
whether a reply can still carry a media and `takes_video_note` for whether the
chat takes a video note. An inline message holds one media,
which after the first answer must have an `InputMedia` type and a `file_id`,
so `InlineEmitter` takes the form of the media that `with_input` gives, a photo
for a sticker, and stages a local file before the edit.

A message is rich or plain as a whole, so one reply through `reply_rich` makes
the inline message a rich message, in which `rich_escape` writes each plain
fragment as markdown that shows the same text. A rich message carries no media
and joins no fragment with a parse mode, so `takes_rich` and `takes_media`
answer by what the message already holds.

The split between `MediaPayload` and `MediaPayloadWithInput` follows which kinds
have an `InputMedia` class in python-telegram-bot. Photos, documents, videos and
audio have one. The six kinds are written out one by one in `payload.py`, since
the media API is too irregular to generate one interface over them:

- `InlineQueryResultCachedAudio` accepts no `title`.
- `InputMediaVideo` requires `supports_streaming=True`.
- `InputMediaVoice` does not exist.
- `PhotoSize` occurs as a sequence in `Message`.
- `InlineQueryResultCachedSticker` accepts neither `caption` nor `title`.
- `InputMediaSticker` is media of a poll option only, and an edit refuses it.
- `VideoNote` has neither `InputMedia` nor `InlineQueryResult` type.

An inline result carries media by `file_id` only, so `stage()` sends locally
produced bytes to the staging chat and reads the `file_id` back off the
resulting message.
