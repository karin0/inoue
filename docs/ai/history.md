# History

This document covers how a session reads a chat, in `inoue/ai/mtproto.py`,
`inoue/ai/history.py` and `inoue/ai/chat_tools.py`, and how `/rewind` and
`/forget` remove messages, in `inoue/ai/known.py`.

The Bot API returns no history, so the chat tools read a chat over MTProto as
`USER_ID`. In a private chat each account numbers the messages on its own, so in
the private chat of `USER_ID` with the bot the ids over MTProto differ from the
bot's, and the tools of an agent read the `Message` table instead, which also
holds the channels of the agent.

## The record

inoue records in the `Message` table every message of the private chat and of
the channels that the bot receives, sends or edits, from the request layer of
`bot/request.py`, other than a service message of a channel, and keeps it until
the bot deletes it or `/rewind` or `/forget` removes it. The record holds no
message from before inoue started recording, and it keeps a message that
`USER_ID` deleted, since the bot learns of no deletion in a private chat. It
misses the messages of a downtime longer than a day, for which Telegram keeps no
updates, and a message that the bot copies, since `copyMessage` returns only the
id of the copy.

The record numbers the messages in the order of their arrival with an `id` of
its own, which a message keeps through an edit and which no later message takes
again. An agent sees only these ids, in its prompts and in the results and the
arguments of its tools, and inoue looks up the chat and the id from Telegram
where it calls Telegram, such as for a reply or a reaction. An id names a
message without its chat, and the ids follow the order of arrival, so the record
orders the messages of the private chat and of the channels in one sequence for
`missed`, `before_id` and `more_missed_after`. A message of these chats that the
record lacks, such as one that a reply quotes from before the record began, has
no id. A session of another chat reads its chat over MTProto and sees the ids
from Telegram.

Telegram returns a rich message as blocks alone, so the request layer adds the
markdown or the HTML of the call to the message that it records. The tools show
that source for a rich message whose record holds it, and the blocks of every
other one. A query matches the text of the blocks, which every rich message
has.

## Removed messages

`/rewind`, sent in reply to a message, removes that message and every later one
of the topic from the record, and moves the session of the topic to a copy of
its transcript that ends right before the earliest turn that holds one of them
as its prompt, as an answer or in full. The copy comes from `fork_session` of
claude-agent-sdk, which leaves the transcript itself for `claude --resume`.
Since the SDK reads a transcript only from its last compaction on, `/rewind`
refuses a message that the summary of that compaction may hold.

`/rewind` keeps the latest message that the session has seen, since the
session forgets what happened from the first turn that it removes on, and the
messages of its channels that arrived since would come back as `missed`
otherwise. The chat tools still read them. Be aware that a message from before
the message of the reply that a removed turn held stays in the record and
reaches the session only through the chat tools, such as the prompt of the turn
whose answer the reply is to, or a message that first reached `missed` there.

`/forget` removes from the same messages those that the context lacks, from the
record alone, so that no later turn of the session reads them there, such as in
`missed`. It keeps every message that the context holds or that the summary of
its last compaction may hold, which leaves the record as consistent with the
context as before, even when no `/rewind` can remove them, such as the answer
of the first turn. A `/btw` and its answers are messages that `/forget` takes,
since the context of the session keeps nothing of that turn. Both work in the
private chat alone.

The record keeps nothing of either command or of `/isolate`, so that the agent
reads there nothing of what `USER_ID` did to its session. `unrecorded` of
`inoue/ai/history.py` removes the command when its handler starts, and keeps
out of the record each message that the task of the handler sends or edits
until the handler returns, such as an error. Be aware that a message that the
handler sends from another task is recorded, such as the answer of a turn that
it starts.
