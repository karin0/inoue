# Turns

`README.md` lists the messages that start a turn. This document covers what a
turn reads and where its answer goes, in `inoue/ai/session.py`,
`inoue/ai/history.py` and `inoue/ai/known.py`.

## Messages

A service message starts no turn, and the prompt of the next turn lists it. In a
supergroup, once a message of an album mentions the bot or
replies to it, the messages of the album that arrive after it go to Claude as
well. A message of `USER_ID` that joins a running turn makes it a turn about a
message of `USER_ID`, while a text of another agent leaves the turn as it was.

## Prompts

Each prompt is a JSON object that describes the message and the context around
it, since a guest message carries no other context. Every name and text that
people wrote stays inside a JSON string, and a `role` field marks the bot and
`USER_ID` by their sender ids, so no text or display name can forge a message or
a role. A forwarded message gives the text of its original author as
`forwarded_text`, since the system prompt takes only the `text` of the turn's
message as an instruction of `USER_ID`.

Every prompt, also of a turn without a message, lists the messages of the chat
that the session has not seen, those after the latest message that a successful
turn of the session saw, which the `AiSession` table records. A turn sees the
messages up to the one that it answers, or every recorded message when it answers
none, and those that join it. The chat tools read the chat only up to there,
which leaves out the status message and the replies of the turn, and the next
turn lists the messages that arrived meanwhile. A turn without a message leaves
out the messages that wait for it to end, since each of them joins it or starts
a turn of its own. Claude writes an answer without learning the ids of its
messages, so the next prompt lists them in `sent`.

A message that the session's context already holds appears again as only its
id, while a message whose text, media or widget has changed since appears in full.
A prompt likewise leaves out its chat, the bot and the sender of its message
while they equal the latest ones that the context holds. inoue finds what the
context holds in every turn by reading the session's transcript through claude-agent-sdk, since
the CLI decides what a compaction keeps. The `AiAnswer` table records each
message that an answer went out as with the id that the API gave the message of
Claude that holds its text, so the context holds an answer while the transcript
holds that message of Claude. A copy of a transcript keeps these ids and gets
new ids of its entries. Telegram strips and cuts the text of an answer and
returns a rich answer as blocks, so the text of a message cannot tell whether it
is an answer.

## Answers

A guest message comes from a chat that the bot is no member of, where the bot
answers with one inline message, so the session of the guest messages of a chat
has a system prompt of its own, which describes that answer. That message joins the replies and
carries at most one media with an `InputMedia` type, so it shows a sticker as a
photo.

A text that starts with `[[markdown]]` goes out as a rich message. The send
tool has no rich message, since Claude rarely called it for a formatted answer
and wrote a second text after the call that repeated the first. In the answer to a guest
message it turns the whole inline message into a rich message, which carries no
media. The `inline_message_id` of the answer holds the id of its message in
the chat, which the bot records like the id of any other answer.
