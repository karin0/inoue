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
it until the bot deletes it or `/rewind` or `/forget` removes it. The record holds no
message from before inoue started recording, and it keeps a message that
`USER_ID` deleted, since the bot learns of no deletion in a private chat. It
misses the messages of a downtime longer than a day, for which Telegram keeps no
updates, and a message that the bot copies, since `copyMessage` returns only the
id of the copy.

## Removed messages

`/rewind` moves the session of the topic to a copy of its transcript that ends
right before the earliest turn that holds one of the removed messages as its
prompt, as an answer or in full. The copy comes from `fork_session` of
claude-agent-sdk, which leaves the transcript itself for `claude --resume`.
Since the SDK reads a transcript only from its last compaction on, `/rewind`
refuses a message that the summary of that compaction may hold.

`/forget` removes the messages from the record alone, so that no later turn of
the session reads them there, as it would read the command and the answers of
`/btw`. The context keeps a message that it holds, which only `/rewind` can
remove.
