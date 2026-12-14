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
A turn decides when it starts whether it allows the shell, which in another
chat only a message marked with `!` does, so it takes, and lets join, the
messages in order up to the first that differs from it there. A message marked
with `!` and one that is not thus never share a turn, and keep their order. A
guest message takes a turn of its own, since it gets one inline answer.

A turn of a visitor runs in the session of `USER_ID` in that chat, since the
visitor takes part in that conversation, which a session of the visitor's own
would leave out. So a visitor starts a turn only where `USER_ID` has a session
or turned AI mode on, which also shows that `USER_ID` reads the chat over
MTProto, while a chat where a visitor mentions the bot may lack both. A reply to
an answer shows the same, so it starts a turn even after the session ended. The
turn of a visitor allows the shell only in the session of an agent, which allows
it in every turn, so a `!` of a visitor allows nothing. The system prompt of an
agent asks Claude to keep the turn about a message of a visitor off the secrets
and the system, since only there a visitor runs the shell.

## Prompts

Each prompt is a JSON object that describes the message and the context around
it, since a guest message carries no other context. The prompt of a turn that
takes several events describes the first at its top level and lists the
others in `joined`, as the events that join a running turn, so that every turn
has one form, and the usual turn, which takes one event, stays as small as it
can. Every name and text that
people wrote stays inside a JSON string, and a `role` field marks the bot,
`USER_ID` and the visitors by their sender ids, so no text or display name can forge a message or
a role. A forwarded message gives the text of its original author as
`forwarded_text`, and a message of a visitor gives its text as `note`, like a
message of another agent, since the system prompt takes only the `text` of a
message of `USER_ID` as an instruction.

Every prompt, also of a turn without a message, lists the messages of the chat
that the session has not seen, those after the latest message that a successful
turn of the session saw, which the `AiSession` table records. A `pre-compact`
turn lists none, since the session sees them after the compaction. A turn of an
agent sees every message that the record holds when it starts, so it sees what
the agents of its channels wrote before it, and an event that joins it shows it
the messages that arrived until then. A session of another chat sees the
messages up to the one that it answers. The chat tools read the chat only up to
there, which leaves out the replies of the turn, and the next turn lists the
messages that arrived meanwhile. `missed` leaves out the messages that wait for a
turn of the session, since each of them comes to Claude in a later turn or joins
this one, and the status messages of the turns. Claude writes an answer
without learning the ids of its messages, so the next prompt lists them in
`sent`.

A message that the session's context already holds appears again as only its
id, while a message whose text, media or widget has changed since appears in full.
A prompt likewise leaves out its chat, the bot and the sender `USER_ID` of its
message while they equal the latest ones that the context holds. A prompt, and
a tool result that shows messages or a pack, gives a note on a sticker as `true`
while it equals the latest note at the same `<pack>/<number>` that the context
holds or that the prompt or the result gave in full before it. The context also
holds each note that Claude wrote with the stickers tool, whose result gives only the address and the time
of the note, since the call holds its text. Only the latest note counts, since
a pack may put another sticker at that number, and the stickers tool reads the
note again with that `sticker` alone. Every other
sender appears in each prompt, so the `role` of a visitor stays in front of
Claude in every turn about a message of the visitor. inoue finds what the
context holds in every turn by reading the session's transcript through claude-agent-sdk, since
the CLI decides what a compaction keeps. The `AiAnswer` table records each
message that an answer went out as with the id that the API gave the message of
Claude that holds its text, so the context holds an answer while the transcript
holds that message of Claude. A call of the send tool holds the message that
it sends except its id, the value of a dice and the note on a sticker, so its
result gives only those, the note only while the context lacks it, and the
context holds that message while the transcript holds the call, unless the data
of its widget has changed since. A copy of a
transcript keeps these ids and gets new ids of its entries. Telegram strips and cuts the text of an answer and
returns a rich answer as blocks, so the text of a message cannot tell whether it
is an answer.

## Answers

A guest message comes from a chat that the bot is no member of, where the bot
answers with one inline message, so the session of the guest messages of a chat
has a system prompt of its own, which describes that answer. That message joins the replies and
carries at most one media with an `InputMedia` type, so it shows a sticker as a
photo.

A text that Claude writes in Markdown goes out as a rich message, whose markdown
Telegram parses. A regular expression in `inoue/ai/known.py` finds the
formatting that Claude means, and leaves out lists, italics and the characters
that plain texts also use, such as `$` before an amount and `~` before a path,
since Telegram's parser would format them and change a plain text. A CommonMark
parser would misjudge Claude's texts in both directions, since it refuses a bold
that closes after a punctuation mark, as in `**标签：**文字`, and takes two paths
`~/a、~/b` as struck through. A mark at the start of a formatted text would not
work, since Claude left out `[[markdown]]`, which the prompts once asked for, in
most formatted texts. A session that started under those prompts writes the mark
until its context is compacted or cleared, so the bot still takes it at the
start of a line and sends the text as a rich message.
The send
tool has no rich message, since Claude rarely called it for a formatted answer
and wrote a second text after the call that repeated the first. In the answer to a guest
message a formatted text turns the whole inline message into a rich message, which carries no
media. The `inline_message_id` of the answer holds the id of its message in
the chat, which the bot records like the id of any other answer.

A turn that fails shows its error in its chat: on the status message of each
message that it answers, in a message of the topic for each event of `USER_ID`
that has no status message, such as a task, and in one message of the topic when
the turn of an agent has neither, such as a wake. The CLI writes an error of the
API, such as an overload, as a message of Claude before it ends the turn with a
result of the same error, so the bot sends only the error of the result. The
log of a turn goes to the log topic even while the turn answers a message, since
a turn takes the events of other updates than the one that started it, and a
reply of the log to that message would join the record that the agent reads.
