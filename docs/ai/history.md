# History

This document covers how a session reads a chat, in `inoue/ai/mtproto.py`,
`inoue/ai/history.py` and `inoue/ai/chat_tools.py`, and how `/rewind` and
`/forget` remove messages, in `inoue/ai/known.py`.

The Bot API returns no history, so the chat tools read a chat over MTProto as
`USER_ID`. In a private chat each account numbers the messages on its own, so in
the private chat of `USER_ID` with the bot the ids over MTProto differ from the
bot's, and the tools read the `Message` table instead.

## The record of the private chat

inoue records in the `Message` table every message of that chat that the bot
receives, sends or edits, from the request layer of `bot/request.py`, and keeps
it until the bot deletes it or `/rewind` or `/forget` removes it. The record
holds no message from before inoue started recording, and it keeps a message that
`USER_ID` deleted, since the bot learns of no deletion in a private chat. It
misses the messages of a downtime longer than a day, for which Telegram keeps no
updates, and a message that the bot copies, since `copyMessage` returns only the
id of the copy.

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

`/forget` removes the same messages from the record alone, so that no later turn
of the session reads them there, and refuses a message that the context holds,
which only `/rewind` can remove. A `/btw` and its answers are messages that
`/forget` takes, since the context of the session keeps nothing of that turn.
