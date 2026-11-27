# History

This document covers how a session reads a chat, in `inoue/ai/mtproto.py`,
`inoue/ai/history.py` and `inoue/ai/chat_tools.py`, how `/rewind` and
`/forget` remove messages, in `inoue/ai/known.py`, and how `/since` bounds what
the sessions of another chat read.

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

The Bot API gives a guest message that a visitor sends in a private chat with
`USER_ID`, and the message that it replies to, the ids of the visitor's account.
inoue finds the message over MTProto by its sender, its date and its text, and
the guest answer to it as the message of the bot after it whose date falls
within the call that answered, give or take the difference between the clocks,
so that the session sees both with the ids of `USER_ID`. A lookup that finds no
message or several fails with an error, since a guess would mix up the messages
of the two accounts. A basic group also numbers its messages per account, and a reply
of a visitor there starts no turn.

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

## The earliest message of another chat

A session of another chat reads its chat from Telegram, where `/rewind` and
`/forget` remove no message. `/since`, sent there in reply to a message, makes
that message the earliest one that the sessions of the chat read, and
`/since all` lets them read all of it again. The earliest message belongs to
the chat, since the chat tools read a chat across its topics, so a bound of one
topic would leave its messages to the sessions of the other topics. Every
session of the chat reads from that message on, also the session of its guest
messages and a session that starts after `/clear`. `MtprotoChat` reads the
bound from the `AiSince` table at each call, so an open session follows it at
once, and applies it to the listing and the search of the `chat` tool, to each
message that a tool reads by its id, and to `missed`.

Claude learns nothing of the bound, as of a `/rewind`. A listing ends at the
earliest message as it does at the first message of a chat, and an earlier id
reads as a missing message. Telegram keeps the command and its answer in the
chat, so the `AiHidden` table holds their ids, and the same reads leave them
out.

The bound holds for these reads alone. Be aware that the context of a session
keeps what it has read until `/clear`, that the directory of the chat keeps the
files that a session saved there, such as the media of an earlier message, that
a message of `USER_ID` in reply to an earlier message shows that message to its
turn, and that no tool bounds a turn with the shell. An agent with a grant on
the chat reads all of it through its `read` tool, since `USER_ID` grants a chat
to one agent, whose turns all have the shell.
