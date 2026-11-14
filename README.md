# inoue

A personal Telegram bot built around one idea: a message is a display that a
program rewrites in place. A command replies once and then keeps editing that
reply, so streamed subprocess output, a paged log viewer and a turn-based game
are the same mechanism seen from different angles.

The programs are written in a language of this repository's own, documented in
`render_core/README.md`. Sending `/render <source>` runs it, the result becomes
the message text, inline buttons become its input, and per-message state
persists across button presses. `examples/redirect_hook.m` is a document that
pipes text through an external command and reports the timings of each stage.

The closest analogy is a creative workshop inside a chat window. Its works are
documents, published by posting them to the channel, and commands, each one
function whose parameter annotations tell `Route` what to pass in. Works build
on each other, and the analogy stops at authorship, since `USER_ID` is the only
author.

## Layout

Three packages, with imports flowing in one direction.

`render_core/` is the language. It knows nothing about Telegram and runs
standalone through `python -m render_core.cli`.

`bot/` is the Telegram layer, described in `bot/README.md`. It does not import
`inoue`: `bot/env.py` declares a `Driver` protocol that `inoue/driver.py`
implements and registers, which keeps this deployment's chat ids, database and
commands out of `bot/`. `inoue` replies through the protocols of `bot/`, and
`AGENTS.md` holds the rules for extending them and the other rules for changing
the tree.

`inoue/` is everything specific to this bot. Its render half spans five
modules. `render.py` handles commands, buttons and callbacks, `render_ctx.py`
holds one render's execution state and trust level, `render_context.py` holds
the variable mapping and the `pm.` store, `render_bridge.py` is the language's
standard library, and `render_lib.py` provides promises and background tasks.
Its Claude half is the subpackage `inoue/ai/`, and the rest of `inoue/` uses
only the names that `inoue/ai/__init__.py` exports.

## Commands as language functions

There is one registry. `@command` puts a `Route` into `bot.dispatch.commands`,
and the docstring of the handler becomes the description that the command menu
of Telegram shows beside it, so `@command` refuses a handler without one.
`Bridge.exec` reaches the same dict through `reroute_cmd`. Before calling,
`Responder.capture` installs a buffer. Each `reply` inside the command still
reaches the chat, and its text is also appended to the buffer and handed back to
the caller as a value. Capture ignores `cached` as well, keeping the command
from editing the reply that the capturing context owns. A command written for
the chat is therefore callable from a document with no adaptation:

    /render exec('/voice ' + btoa(8434178615911931332)).then({ r ↦ edit_message(r) })

One registry is why `/yt`, `/voice`, `/rg` and the rest need no binding table
and cannot drift out of sync with the language.

## Documents

A document is a named program. Posting one to `CHAN_ID`, as `USER_ID` or as the
channel, saves it: `handle_render_doc` renders the post, and when the source
declares a name, `db.save_doc` stores it under the post's own message id.
Editing the post so that it declares no name deletes the document. The channel
is the editor and its history is the revision log, while the `Doc` table is the
index `/ls` reads, whose links point back at the original posts.

A trusted render can also load a document from a file. `DOC_OVERRIDE_DIR` names
a directory of `<name>.m` files that it prefers over the database, and
`DOC_SEARCH_PATH` names further directories that it reads when the database has
no such document. `/submit <name>` posts a file from the override directory to
the channel, which sends it through the ordinary save path, and moves the file
aside so that the saved document takes over.

A visitor reaches a document only when its name starts with one of
`ALLOWED_VISITOR_DOC_PREFIXES`.

## Variables

The language leaves `:=`, `+name` and `-name` to the mapping its host passes to
`Engine`. Here that mapping is `render_context.OverriddenDict`, which freezes a
key written by any of them, so the first value outlasts every later assignment
in the render. `create_data` puts context values such as `_user_id` and
`_chat_id` among the frozen keys before rendering.

Every name under `pm.` is stored in the database, so its value outlives the
render and every document shares it. Any document can change such a value, so
nothing trusted may depend on one. A frozen write to a `pm.` name stays local to
the render.

## Trust

Three levels, decided in three places.

`inoue/__main__.py` decides whether an update is handled at all. It passes when
the sender is `USER_ID`, when the sender is the channel `CHAN_ID` itself, in
the channel or in its automatic forward to `GROUP_ID`, or when the sender is
listed in `VISITOR_USER_IDS`. The sender of a callback query is whoever pressed
the button, so under a post of the channel only the buttons that `USER_ID`
presses work. A private message of a bot in `REMOTE_AGENT_BOTS` passes only
to `inoue/ai/remote.py`, which takes it when `REMOTE_AGENT_KEY` signed it. Everything else is dropped with a warning, and an update
from a chat in `IGNORE_CHAT_IDS` is dropped silently before any of these
checks.

`RenderContext.__init__` decides whether a render is trusted, from `USER_ID` and
`CHAN_ID`. The builtins that `render_bridge.py` marks `@trusted`, such as
`system`, `read_file`, `write_file`, `communicate` and `evil`, are reachable only
from there, while `@public` ones are reachable by anyone whose update survived
the first level.

A document may call `escalate()` to run trusted after a visitor expanded it, and
the call succeeds only in a render of a saved document. It is a claim by the
document's author that every trusted builtin the document reaches does the same
thing whoever expanded it. A visitor who presses a button can send any callback
data, so every flag, `_btn`, `_mem` and `_state` is visitor input, and so is
every `pm.` name. An escalating document passes none of them to a trusted
builtin and never uses them to decide whether to call one. A flag may not name
one of the `HOST_KEYS` in `render.py`, so the context values the host writes,
such as `_user_id` and `_trusted`, are genuine or absent. Nothing verifies the
claim, and no mechanical check can. A taint mark on a visitor value is lost
through `str.split`, `+` or an f-string, and a flag that only selects a branch
steers a trusted call without any visitor value reaching it. A gate that refuses
trusted builtins once a render has both escalated and read callback data also
refuses benign documents and still misses `pm.` names. The safety therefore
rests on keeping the escalating documents under `ALLOWED_VISITOR_DOC_PREFIXES`
few and reviewing each one, and
`SELECT name FROM Doc WHERE text LIKE '%escalate%'` lists them.

Inside the language the names `os` and `sys` are bound to the `Bridge` object,
so source reaching for `os.system` finds the guarded method. simpleeval refusing
attribute names that start with an underscore is what keeps the real modules out
of reach. `evil` evaluates Python with the real `os` and `sys` in scope, which is
one reason it is trusted. The evaluator in `render_core/context.py` sets no
`allowed_attrs`, so a document can read every other attribute of every object it
can name, which is why the fields of `SubDoc` start with an underscore. A public
method added to `Engine`, `SubDoc` or `Bridge` that returns or accepts a callable
would be reachable from documents. A per-type attribute whitelist would close
that, at the cost of breaking every document that reads an attribute of a type
the list omits.

## Claude

When `USER_ID` mentions the bot in a chat the bot is not a member of, Telegram
delivers a guest message, and `inoue/ai/` answers the text with Claude Code
through claude-agent-sdk, on the subscription that the system `claude` is logged
in with. `/ai` turns the same answering on or off for the messages of `USER_ID`
in the current chat or topic, which can be the private chat with the bot or a
supergroup, where only a message that mentions the bot or replies to it counts.
An edit of a message starts no turn, and commands keep their usual handling.
In a guest message, a text that asks for a conversion keeps its usual handling
too: a bare mention, a URL alone or followed by `q`, which downloads the video, a
URL followed by `voice` or by the parameters of a voice conversion, the
parameters of a voice conversion in reply to audio or video, and the `rembg` of
a sticker conversion. A guest message that replies to a recent answer continues
the conversation, so it goes to Claude with its media. In AI mode only commands
convert, and every message with text or content, such as media, a location or a
poll, goes to Claude, while a service message starts no turn and the next turn
finds it among the missed messages. The messages of an album come to one turn,
which waits until no more of them arrive. In a supergroup, once a message of an
album mentions the bot or replies to it, the messages of the album that arrive
after it go to Claude as well. In the private chat of `USER_ID`, a message that
arrives while a turn runs joins that turn after its next tool call, where Claude
reads it as a message of the owner, and its status message says so until the
turn ends. A turn that calls no more tools leaves the message to start the next
turn, and the bot marks that message with a 👾 reaction.
Each text that Claude writes in a turn, before or after a tool call, and each
media that it sends goes out at once as a reply of its own to the message of the
turn, or to the message whose id a leading `[[reply_to:<id>]]` of a text gives,
while a status message above them names the running tool, or the step of a
compaction, until the turn ends and shows each text while Claude writes it. In
the private chat, the thinking of Claude that arrives with text goes out the
same way. A text
that fails with a flood wait or a network error is sent again, which may post it
twice, and the turn goes on without a text that Telegram refuses. The answer to a
guest message is one inline message, which joins the replies and carries at most
one media with an `InputMedia` type, and it shows a sticker as a photo.

The sessions of the private chat of `USER_ID` with the bot differ from those of
another chat as the table lists. The paragraphs below describe each feature, and
the last column gives the cause of each difference, which is a limit of
Telegram, the other people who write in the chat or read its answers, or a
choice, since only an agent, which works for `USER_ID` in a topic of the private
chat, needs the feature.

| | Private chat of `USER_ID` | Another chat | Cause |
| --- | --- | --- | --- |
| Directory | `AI_CWD`, or the directory that `/clear` gives | `assets/ai_chats/<chat id>` | others write |
| Shell, written files and files outside the directory | every turn | a turn whose text starts with `!` or `！` | others write |
| Tools that read and post in other chats as `USER_ID`, and the edit and request tools | yes | no | others read |
| Widgets | yes | no | Telegram accepts a widget only in a private chat |
| Pages of the Mini App | yes | no | choice |
| History of the chat | the `Message` table | MTProto as `USER_ID` | the Bot API returns no history |
| Answer to a guest message | | one inline message with at most one media, and no react tool | the bot is no member of the chat |
| Turn about a reaction of `USER_ID` | yes | no | the bot gets no reaction of a guest chat, and a choice elsewhere |
| `/rewind` and `/forget` | yes | no | they act on the `Message` table |
| Schedule, tell and name tools, wakes, `/fork`, `/name`, `/agents` and `/btw` | yes | no | choice |
| Message that arrives while a turn runs | joins the turn | starts the next turn | choice |
| `pre-compact` turn | yes | no | the turn writes files |
| Idle session | wakes while turns without a message are left | compacts a large context and closes | choice |

Each chat or topic has one session, recorded in the `AiSession` table, and the
guest messages of a chat share one. The sessions of the private chat of
`USER_ID` with the bot run in `AI_CWD` by default, and those of another chat run in
`assets/ai_chats/<chat id>` under inoue's directory, so that a turn without the shell reaches only the
files of its own chat. A session appends the `AGENTS.md` of its directory, when
the file exists, to its system prompt. Sent in the chat, `/clear` starts a new session in the
directory of the session it ends, or in the private chat of `USER_ID` in the
directory that follows the command, absolute or relative to `AI_CWD`, which
`AiSession` keeps for the topic, while the tasks of the topic stay. In that chat, `/fork` copies the session into a
new topic, in the directory that follows the command or in the session's own,
along with the chats that `USER_ID` allowed the session to reach. The first turn of the copy runs at once as the
event `wake`, since the CLI writes the copy only in a turn, so the copy goes on with the work of the session. The event gives a
directory of the copy that differs from the session's, since the copy keeps the tool definitions of the session, whose shell tool gives the session's directory. The session's
lock keeps its own turns out until then. `/btw` answers the text that follows it
in a fork of the session, as the `pre-compact` turn below does, so the context of
the session keeps nothing of that turn. A task that Claude sets with `ephemeral`
runs its turn in such a fork too, so what the turn reads stays out of the
context, and the turn hands its result over in files, in the chat, or in another
task. `/compact` compacts
its context at once, with a status message that names each step and ends with
the result, and closes the session until its next turn, so the session
does not wake, `/usage` shows the size of its context and the subscription's quota, and `/session` prints the command that opens a fork of it
in the CLI, and in the private chat of `USER_ID` the id of its agent. In that
chat, `/agents` lists each open session and each agent that
has a task, with its session id once it has one, its directory, whether a turn runs or when it wakes,
compacts or closes, the size of the context of a loaded session, with the part that the system prompt and the tools take while its CLI runs, and its tasks and the texts that wait for
it, in a rich message that ends with the time of the list. Its buttons show the list again, stop an
open session, interrupting its turn and closing it until its next turn, and
wake an agent at once, which shows what it does while `USER_ID` is away without
a message of `USER_ID` in its topic. `/greet` and the notice that inoue sends
once it starts show the same state of each open agent.
The session runs in Claude Code's restricted mode, which loads by itself
only the managed settings of the host and no `CLAUDE.md` file, and inoue passes
it the settings file of `AI_SETTINGS`. The hooks of either can record the
session for `USER_ID` to audit. Its tools search and fetch the web, read and search the
chat, read files with Claude Code's Read tool, write files with its Write and
Edit tools, and run commands through
`inoue/ai/shell.py`. Through `inoue/ai/send.py`,
they send a file of the host with an optional caption, the media of a message, a sticker, which
`inoue/ai/packs.py` shows by its pack, a dice, or a rich message written in Markdown,
and react to a message with an emoji. In the private chat of `USER_ID`, they
also send a widget from an HTML file with an optional caption, and the send tool points Claude to
`inoue/ai/widget.md` for how to write one, and edit the chat data of such a
widget. The media tool shows a widget as a screenshot in headless Chromium from
`inoue/ai/screenshot.py`. The `AiWidget` table keeps
the executable that answers the requests of such a widget, which
`inoue/ai/widgets.py` runs like a shell command for each `widget_query`, so that
a request needs no turn.
Through `inoue/ai/pages.py`, they also publish an HTML file as a page of the
main Mini App of the bot, and the page tool points Claude to `inoue/ai/page.md`
for how to write one. A link to the Mini App carries the id of a page in its
`startapp`, which reaches inoue in the init data that Telegram signs. Telegram
opens `inoue/ai/page.html`, which fetches the file of the page with the init
data, so that inoue gives a page only to `USER_ID`. inoue checks the signature
of Telegram's own key, which a holder of the bot's token cannot forge. The
`AiPage` table keeps the file of each page, the topic whose agent published it
and the executable that answers its requests like those of a widget, and a page
keeps its state in the files of that executable.
Through `inoue/ai/transcript.py`, they search the session's own transcript,
which keeps the tool results that a compaction leaves out of the context. The
CLI gives the transcript's path only to a hook, so a PreToolUse hook on that tool
and on the shell tool records its directory, which every session of one working directory shares, and
a fork of the session searches the session's transcript. The `AiStickerPack` table keeps the packs that Claude saves for
every chat, and `AiStickerNote` keeps the notes that Claude writes about a sticker
by the sticker's unique id and pack, which the stickers tool searches or lists for a pack.
Each agent of the private chat of `USER_ID` writes only its own note on a sticker and
reads the notes of every agent, so the agents share what a sticker shows while each note
tells whose experience it records. Every other session writes the note of an unknown author.
A prompt or the history gives a sticker with its number in its pack and its notes, and fetches the pack again for every listing, since a pack's stickers can change. The tools stay the same in every
turn, since Claude Code announces in the context each tool that a session gains or loses, so commands run,
files are written, and a file outside the session's directory is read or sent, only in every turn of the private chat
of `USER_ID` with the bot, where nobody else writes, and in a turn of another chat whose text starts with `!` or
`！`. `USER_ID` should start a message with either only after reading what that
turn can reach, because text that others wrote in the chat could otherwise make
the session act on the machine. Restricted mode keeps the file tools in the
directories that `--add-dir` gives, so inoue gives `/` and its PreToolUse hook in
`inoue/ai/shell.py` decides each path.

The system prompt asks Claude to leave secret values, file paths and other
private details out of an answer that `USER_ID` did not ask to show, except in
the private chat of `USER_ID` with the bot, where nobody else reads the answer.
Only the bot that is no member of a chat answers a guest message there, so the
session of the guest messages of a chat has a system prompt of its own, which
describes an answer as one inline message, and it has no react tool.

Each prompt is a JSON object that describes the message and the context around
it, since a guest message carries no other context, and outside the private
chat of `USER_ID` with the bot it states whether commands run and files are
written in this turn. The Bot API leaves out the link preview of a message, so
the prompt and the media tool of that private chat ask Telegram for it over
MTProto, since a preview can hold a page that a web fetch cannot read, such as a
post on X. It also lists the latest messages
of the chat since the one that the session's last successful turn answered,
which `AiSession` records, so a turn that allows the shell reaches them too. The
chat tools read the chat only up to the message that the turn answers, which
leaves out the status message and the replies of the turn, and the next turn
lists the messages that arrived meanwhile. The chat tool returns JSON as well, and it shows content other than text and files,
such as a location, a poll or a service message, as the JSON that the Bot API
or Telethon gives for it. Every name and text that people wrote stays
inside a JSON string, and a `role` field marks the bot and `USER_ID` by their
sender ids, so no text or display name can forge a message or a role. A
forwarded message gives the text of its original author as `forwarded_text`,
since the system prompt takes only the `text` of the turn's message as an
instruction of `USER_ID`.

The chat tools read a chat over MTProto as `USER_ID` through `inoue/ai/mtproto.py`,
and also show the profile of the sender of a message, or of the original author
of a forwarded one. Telegram identifies a file by the account that reads it, so
the bot sends again only a sticker of such a message, which it finds in the
Bot API's copy of the pack at the position it has over MTProto. In a private chat each account numbers the messages on its
own, so in the private chat of `USER_ID` with the bot those ids differ from the
bot's, and the tools read the `Message` table through `inoue/ai/history.py`
instead. The profile tool there finds the account in that table and reads its
profile over MTProto by its id, which Telethon resolves only from its cache, so
an account missing from the cache resolves by its username or after fetching
the dialogs. inoue records there every message of that
chat that the bot receives, sends or edits, from the request layer of
`bot/request.py`, and keeps it until the bot deletes it or `/rewind` or `/forget` removes it. The record holds no message from before inoue
started recording, and it keeps a message that `USER_ID` deleted, since the bot
learns of no deletion in a private chat. Sent in reply to a message of a topic,
`/rewind` removes that message, every later one of the topic and the command
from the record, and moves the session of the topic to a copy of its transcript
that ends right before the earliest turn that holds one of them as its prompt,
as an answer or in full. The copy comes from `fork_session` of
claude-agent-sdk, which leaves the transcript itself for `claude --resume`.
Since the SDK reads a transcript only from its last compaction on, `/rewind`
refuses a message that the summary of that compaction may hold. `/forget` removes
the same messages from the record alone, so that no later turn of the session
reads them, as it would read the command and the answers of `/btw`. It refuses
when the context holds one of them, which only `/rewind` can remove. The messages
stay in the chat, and the bot reacts to the command once it has removed them. It misses the messages of a downtime
longer than a day, for which Telegram keeps no updates, and a message that the
bot copies, such as one that `/play` replays, since `copyMessage` returns only
the id of the copy.

The sessions of the private chat of `USER_ID` with the bot also read and post in
other chats as `USER_ID` through `inoue/ai/peers.py`, where a post can wait for
the replies to it. Since what Claude reads there can steer what it posts as
`USER_ID`, the session reaches a chat, or one topic of it, only after `USER_ID`
allows it with a button that the bot sends when Claude first asks for it. The
`AiGrant` table keeps each grant until `USER_ID` revokes it with the button that
replaces the first one or with the button of the grant in `/grants`, which lists
the grants of every agent, or until the session ends with `/clear`. Only the
buttons show the answer, and the text stays the request, since Claude reads the
request in the record of the chat and could take an answer there for the state
of its grant. The other chats lack these tools, since their members could read
what the session reads.

These sessions also run turns without a message, whose prompt gives their cause
and the time. Through `inoue/ai/schedule.py`, Claude sets, lists and cancels
tasks of its topic, each of which starts a turn of its own at its time. Claude
calls the session of each topic an agent, and through the tell tool it may send
a text to any agent whose id `USER_ID` tells it. `/name` in a topic gives its
agent an id, which may change, and an agent without one has the id
`topic-<topic>`, and each turn of an agent carries its id. `/name` may also give the agent a name after the id, and the
agent may give itself one or remove it through the name tool, while `/name`
without a name keeps the one that the agent has. Telegram
shows one name for the bot, so the name appears in what Claude reads, as the
name of the bot in the turns of that agent and as the sender of each message
that the agent wrote, in the request of that agent for a grant and in
`/agents`. inoue keeps the topic in every record, such as a task or a
button, and shows the id that the agent has when Claude reads the record. Since
what an agent writes reaches only its own topic, that agent replies through the
tell tool too. The
bot posts the text in that agent's topic under a button that names the sender,
so that `USER_ID` sees where the turn comes from, and the turn carries the post
as the message of another agent. `describe` reads the sender from the button, so
the post keeps its sender wherever the chat tools show it, and shows its text as
`note`, which the prompt leaves out of what instructs Claude. The text waits for
its turn in the `AiTask` table like a task due at once. A reaction of `USER_ID`
to a message of that chat starts a turn of the agent that wrote the message,
which is the sender that the button names, or else the agent of the message's
topic, and a reaction of an agent to a text of another agent starts a turn of
that agent, so that the writer of a message learns how it was taken. Telegram
gives a reaction without its topic, so inoue finds the message in the record of
the chat. A reaction waits for its turn in the `AiTask` table like a task due at
once, and the turn replies to the message when the message lies in its topic.

The agents of two bots reach each other through `inoue/ai/remote.py` when each
bot lists the other in `REMOTE_AGENT_BOTS` and both hold the same
`REMOTE_AGENT_KEY`, and when BotFather has Bot to Bot
Communication Mode on and Restrict Bot Usage off for both. An agent of another
bot has the id `<agent>@<username>`, which the tell tool takes like the id of a
local agent. The bots exchange private messages, since Telegram gives the bot
that sent a message, so a message proves which bot its agent belongs to, while
that bot vouches for the id of the agent. Each message carries its HMAC under
the key and the time of its sending, so the token of a bot alone sends no text
to the agents of the other. The bot posts such a text in the
topic of its agent like a text of a local agent, where a second button holds
the name that the sender gave itself, since the bot cannot ask for it later.
Telegram tells a bot nothing about the reaction of another bot, so a reaction
to such a post also travels as a message, in reply to the message of the text,
and so does the refusal of a text for an agent that the bot lacks, which starts
a turn of the sender. Each bot counts the turns without a message of `USER_ID`
for its own agents, so a text costs its sender one turn there and the turn that
it starts is one of the receiver's. The
`AiTask` table keeps a task by the Unix time it falls due, so a change of the
host's time zone moves no task, and a task that fell due while inoue was stopped
runs once inoue starts. A session idle for most of the prompt cache's hour wakes
for a turn while the cache still holds its context. Such a turn sends no status
message, so the chat sees only what Claude writes and sends, and what it writes
and sends replies to the post of another agent's text, or to no message, unless a
text starts with `[[reply_to:<id>]]`. Claude Code asks a turn
that ends without a text for one, so a text of only `[[silent]]` stays out of the
chat. After each message or reaction of
`USER_ID`, only a fixed number of wakes, and of tasks, texts and reactions that a turn
without a message sets or sends, may run, where each counts once it is set, so a loop of
turns that Claude keeps alive ends. The count and the wakes live in memory, and
inoue restarts the count when it starts. A task that a turn about a message of
`USER_ID` sets carries the intent of `USER_ID`, so it counts against no limit,
and when its turn fails, the bot reports the failure to the chat with its note
instead. A turn without a message also tells Claude the quota while a quota
window has less left than a reserve for the turns about messages of `USER_ID`,
which shrinks with the time until the window resets, so a window about to reset
can be used up. The quota also counts as low until a window resets once the CLI
rejects a turn, and, when the CLI reports no used share of the windows, once its
status for a window is other than `allowed`. inoue leaves to Claude how much
such a turn does, since a wake that keeps the prompt cache costs less than
writing the context into the cache again.

A message that the session's context already holds appears again as only its
id, and an answer of the bot as its id and the id of the message it answered,
or its id alone when its turn answered no message, while a message whose text, media or widget has changed since appears in full. A prompt
likewise leaves out its chat, the bot and the sender of its message while they
equal the latest ones that the context holds. inoue finds these in every turn by reading the session's transcript through
claude-agent-sdk, since the CLI decides what a compaction keeps.

Each command runs in a transient systemd user scope with a time limit, so systemd
kills every process it started, including those started with `setsid`, even when
inoue has crashed, and inoue stops the scope as soon as the command's shell
exits. A command finds the ID of its session, which `claude --resume` takes, in
`INOUE_SESSION_ID`, and in the private chat of `USER_ID` the id of its agent in
`INOUE_AGENT_ID`, so a tool such as a GitHub client can record which session
ran it and which agent the tell tool can reach.

A command also calls the session's other tools of inoue with `inoue <tool>`,
which takes the arguments as a JSON object on its stdin or as its second
argument, so a script passes a tool what it computes, such as the new data of
a widget, and Claude writes only the script. The description of the shell tool
gives only the command, whose `--help` describes the rest, since few commands
call a tool. `inoue/ai/tool_socket.py` serves the calls on a Unix socket in a
temporary directory that lasts as long as the command, and reaches each tool
through the session's MCP server like Claude Code, so a call checks its
arguments and counts against the turn in the same way. Claude Code records
only the command and its output, so a PostToolUse hook on the shell tool
returns a line for each call, with the tool and the start of its arguments and
of its result, as its `systemMessage`. The CLI writes that text to the
transcript and leaves it out of the context, so the transcript tool finds the
calls while Claude reads only what the command printed. Claude Code's own
tools, such as the web search, run inside the CLI, where a command cannot call
them.

inoue must be the only process that resumes a session, since two processes
resuming one session fork its transcript without an error. A session also
resumes only while its transcript lasts, and every start of a CLI that shares
the configuration directory deletes the transcripts older than
`cleanupPeriodDays` of its settings, 30 days by default, after which each turn
of the session fails until `/clear`. A session idle for
most of the prompt cache's hour that does not wake compacts its context while
the cache still holds it and closes, so the next turn resumes from the summary, if the context is
large enough that reading it uncached would cost more than losing its detail.
The `AiSession` table keeps when the idle period of each open session ends, and
whether a guest message loaded the session, which decides its tools. A restart
arms the period again, so a period that ended while inoue was stopped ends at
once, and leaves the session closed until its next turn when the cache expired
in that time. A wake or a compaction stores the next period when it starts, since its first
request renews the cache, so a session that dies in one wakes or compacts again
when that period ends. A wake or a compaction that the stop interrupts runs
again once inoue starts, since the stop stores its period as ended then. Claude Code resumes a session with the system prompt and the
tool definitions of its start or of its last compaction, and only announces each tool
that the session gains or loses, so a restart that changes them keeps the cache,
and the changed texts reach a session after its next compaction or `/clear`. A restart that changes the
model loses the cache, and the restored period then reads the context uncached
once, as the next turn would. The `AiTask` table keeps only the tasks, since
Claude lists and cancels them.
Every compaction summarizes the chat under headings that inoue gives through a
PreCompact hook in place of Claude Code's headings for coding, and the summary
lists each answered message with its id, so a later turn can read the message
again through the chat tools. The summary comes from an inference that runs no
tool, and no session can resume the messages before a compaction, so in the
private chat of `USER_ID` the hook first runs a turn of the event `pre-compact`
in a fork of the session, which resumes the context before the compaction,
writes no transcript and never compacts, where Claude can write to files what
the summary would lose. The turn follows the rules of a wake but takes none of
its count, the session's lock keeps other turns out until the compaction ends,
and a failure or the time limit of the turn leaves the compaction to go on with
a warning. The turn carries the text of `PRE-COMPACT.md` in the session's
directory, when the file exists, as instructions of the owner, which can say what
to write and where, close to the end of the context and outside the system
prompt, whose change would leave the prompt cache of the session invalid. A
PostCompact hook saves the analysis and the summary of each compaction of that
chat as `compactions/<time>.md` in the session's directory, since the CLI keeps
only the summary, and only in the context and the transcript.

Reading a chat over MTProto needs a Telethon session file logged in as `USER_ID`, which this
command creates once, asking for the login code on the terminal:

    set -a; . ./.env; set +a; uv run python -c "import os; from telethon.sync import TelegramClient; TelegramClient(os.environ['TELETHON_SESSION'], int(os.environ['TELETHON_API_ID']), os.environ['TELETHON_API_HASH']).start()"

## Configuration

Every value is read from the environment when inoue starts, and a missing
required one crashes startup. Concrete values live in a gitignored `.env`. Once
started, inoue keeps only the variables of the user's paths, locale and session
bus in its environment, so no process it starts, such as a command or Claude
Code with its hooks, inherits a secret. Claude Code and the commands of its shell
tool also get each variable `AI_ENV_<NAME>` as `<NAME>`, such as a
`GIT_CONFIG_GLOBAL` of their own, while the other processes of inoue do not. These
variables must hold no secret, and a path among them must be absolute, since
Claude runs in several directories. The kernel still shows the environment
that inoue started with in `/proc/<pid>/environ`, which every process of the
same user can read, so a secret stays out of reach of commands only when it
reaches inoue some other way than its starting environment.

| Required | |
| --- | --- |
| `ME` | instance name, which marks its logs and whose lowercase form names the default database file, the pid file and the scopes of Claude's commands |
| `TELEGRAM_BOT_TOKEN` | bot token |
| `USER_ID` | the one user this bot serves |
| `CHAN_ID` | channel where documents are authored and saved |
| `GROUP_ID` | group that receives the channel's automatic forwards and the quiet notifications |
| `MEDIA_STAGING_CHAT_ID` | chat where media is uploaded to obtain a file id |

| Optional | |
| --- | --- |
| `DB_FILE` | SQLite path, `<me>.db` in the working directory by default |
| `LOG_THREAD_ID`, `MEDIA_STAGING_MESSAGE_THREAD_ID` | forum topic ids for the notifications sent to `USER_ID` and for media staging |
| `VISITOR_USER_IDS`, `IGNORE_CHAT_IDS` | comma-separated id lists of visitors and of chats to ignore |
| `REMOTE_AGENT_BOTS` | comma-separated usernames of the bots whose agents exchange texts with the agents of this one |
| `REMOTE_AGENT_KEY` | the secret that these bots share with this one to sign those texts, required with `REMOTE_AGENT_BOTS` |
| `TRUSTED_IDS` | chats besides `USER_ID`, `CHAN_ID` and `GROUP_ID` whose command menu lists every command |
| `ALLOWED_VISITOR_DOC_PREFIXES` | document name prefixes a visitor may expand |
| `DOC_OVERRIDE_DIR`, `DOC_SEARCH_PATH` | file lookup for documents, the second colon-separated |
| `RG_CWD`, `UPDATE_CWD` | working directories for `/rg` and `/update` |
| `AI_CWD` | directory that Claude's sessions and commands of the private chat of `USER_ID` run in, absolute or relative to inoue's, which enables Claude |
| `AI_SETTINGS` | a Claude Code settings file for every session, such as its hooks |
| `AI_PAGE_LISTEN` | `<host>:<port>` where inoue serves the main Mini App of the bot, which lets Claude publish pages. BotFather sets the URL of the main Mini App, an HTTPS address whose requests a reverse proxy forwards there |
| `AI_STATUS_COMMAND` | a command that inoue runs whenever the quota changes, with the quota on its stdin as the `session_id` and `rate_limits` of the status line input of Claude Code, since the CLI draws no status line for a session of the SDK |
| `TELETHON_SESSION`, `TELETHON_API_ID`, `TELETHON_API_HASH` | the Telethon session file and the API credentials from my.telegram.org, all three letting Claude read the chats other than the private chat of `USER_ID`, read the profiles of senders in every chat, and post in other chats as `USER_ID` |
| `YT_DLP_COOKIE_FILE` | cookies for yt-dlp |
| `MOTTO_FILE`, `SENTENCES_BUNDLE_DIR`, `HITOKOTO_TYPES`, `HITOKOTO_BANNED` | sources for `/greet` and `hitokoto()` |
| `LOG_FILTER_WORDS` | space-separated substrings that drop a log record at INFO or below |
| `LOCAL_SERVER`, `LOCAL_MODE` | a self-hosted Bot API server and its `--local` mode, which raises the upload limit from 50 MB to 2000 MB |
| `DEBUG`, `TRACE`, `TRACE_QUIET` | the first two take `1` and raise logging to that level, `TRACE` also traces the engine, and `TRACE_QUIET=1` trims that trace |

A module named `conf` on the import path may define `handle_help`, which then
replaces the default `/help`.

## External programs

`ffmpeg` with `libvpx-vp9` and `ffprobe` for audio and video, `rg` for `/rg`,
`gifski` for animated stickers, `bash` for `/run`, `sh` for the
`system` and `communicate` builtins, a `run.sh` in `UPDATE_CWD` for
`/update`, and `claude` and `systemd-run` with a running systemd user instance
for Claude, and the headless Chromium of Playwright with a color emoji font
for the screenshots of widgets. A command of `/run` or `/update` that prints a line
`INOUE_SEND_FILE=<path>` has the bot send that file.

## Running

Python 3.14 and uv. `uv run python -m inoue` starts the bot, which polls for
updates and holds `<me>.pid` in the working directory. It drops the updates that
arrived while it was stopped, since running them at once would answer requests
that have gone stale, and a Bot API server that the bot never logged out of
keeps the updates that another server has handled.

`uv sync --all-extras` and `uv run playwright install --only-shell chromium`
prepare the tree, and `.github/workflows/ci.yml` runs
ruff check, ruff format, pyright and pytest over it.
`render_core/test_render.py` covers the language and `tests/` covers the bot.
The BPM detection tests and the tests of the frames that the media tool shows
call `ffmpeg`, and the tests of the screenshots of widgets call Chromium.
