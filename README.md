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

## Documents

A document is a named program. Posting one to `CHAN_ID`, as `USER_ID` or as the
channel, saves it under the name that its source declares, and editing the post
so that it declares no name deletes the document. The channel is the editor and
its history is the revision log, while `/ls` lists the documents with links
back to the original posts.

A trusted render can also load a document from a file. `DOC_OVERRIDE_DIR` gives
a directory of `<name>.m` files that it prefers over the database, and
`DOC_SEARCH_PATH` gives further directories that it reads when the database has
no such document. `/submit <name>` posts a file from the override directory to
the channel, which sends it through the ordinary save path, and moves the file
aside so that the saved document takes over.

A document calls a command of the chat through `exec`, which hands back what the
command replied as a value:

    /render exec('/voice ' + btoa(8434178615911931332)).then({ r ↦ edit_message(r) })

## Variables

The language leaves `:=`, `+name` and `-name` to its host. inoue freezes a key
written by any of them, so the first value outlasts every later assignment in
the render, and it puts context values such as `_user_id` and `_chat_id` among
the frozen keys before rendering.

Every name under `pm.` is stored in the database, so its value outlives the
render and every document shares it. Any document can change such a value, so a
trusted builtin must not depend on one. A frozen write to a `pm.` name stays local to
the render.

## Trust

inoue handles an update when the sender is `USER_ID`, when the sender is the
channel `CHAN_ID` itself, in the channel or in its automatic forward to
`GROUP_ID`, or when the sender is listed in `VISITOR_USER_IDS`. The sender of a
callback query is whoever pressed the button, so under a post of the channel
only the buttons that `USER_ID` presses work. inoue drops every other update
with a warning, and drops an update from a chat in `IGNORE_CHAT_IDS` silently
before any of these checks.

A render of `USER_ID` or `CHAN_ID` is trusted, and only a trusted render reaches
the builtins that act on the host, such as `system`, `read_file`, `write_file`,
`communicate` and `evil`. A visitor reaches a document only when its name starts
with one of `ALLOWED_VISITOR_DOC_PREFIXES`.

A document may call `escalate()` to run trusted after a visitor expanded it, and
the call succeeds only in a render of a saved document. It is a claim by the
document's author that every trusted builtin the document reaches does the same
thing whoever expanded it. A visitor who presses a button can send any callback
data, so every flag, `_btn`, `_mem` and `_state` is visitor input, and so is
every `pm.` name. An escalating document passes none of them to a trusted
builtin and never uses them to decide whether to call one. inoue cannot verify
the claim, so the safety rests on keeping the escalating documents under
`ALLOWED_VISITOR_DOC_PREFIXES` few and reviewing each one, and
`SELECT name FROM Doc WHERE text LIKE '%escalate%'` lists them.

## Claude

inoue answers the messages of `USER_ID` with Claude Code through
claude-agent-sdk, on the subscription that the system `claude` is logged in
with. `/ai` turns the answering on or off for the current chat or topic.

| Chat | Messages that start a turn |
| --- | --- |
| A chat that the bot is no member of | a guest message, which mentions the bot or replies to a recent answer |
| The private chat with the bot, after `/ai` | every message with text or content, such as media, a location or a poll |
| A supergroup or its topic, after `/ai` | a message that mentions the bot or replies to it |

Commands keep their usual handling, and so does a guest message that asks for a
conversion with a bare mention, a URL alone or followed by `q` or `voice`, the
parameters of a voice conversion, or `rembg`. An edit of a message starts no
turn, and the messages of an album come to one turn.

In the private chat, a message that arrives while a turn runs joins that turn
after its next tool call. A turn that calls no more tools leaves the message to
start the next turn, and the bot marks that message with a 👾 reaction.

Each text that Claude writes in a turn, before or after a tool call, and each
media that it sends goes out at once as a reply of its own. Until the turn ends,
a status message above them shows the running tool, or the step of a compaction,
and each text while Claude writes it. In the private chat,
the thinking of Claude that arrives with text goes out the same way. A text that
fails with a flood wait or a network error is sent again, which may post it
twice, and the turn goes on without a text that Telegram refuses.

Claude searches and fetches the web, reads and searches the chat, reads and
writes files, runs commands, sends a file of the host, the media of a message, a
sticker, a dice or a rich message written in Markdown, and reacts to a message
with an emoji.

The sessions of the private chat of `USER_ID` with the bot differ from those of
another chat as the table lists. The last column gives the cause of each
difference, which is a limit of Telegram, the other people who write in the chat
or read its answers, or a choice, since only an agent, which works for `USER_ID`
in a topic of the private chat, needs the feature.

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
| Idle session | wakes for a turn, within the limit that Agents below gives | compacts a large context and closes | choice |

In another chat, `USER_ID` should start a message with `!` or `！` only after
reading what that turn can reach, because text that others wrote in the chat
could otherwise make the session act on the machine. The system prompt there
asks Claude to leave secret values, file paths and other private details out of
an answer that `USER_ID` did not ask to show.

### Commands

| Command | |
| --- | --- |
| `/ai` | turns the answering on or off for the chat or topic |
| `/clear [directory]` | starts a new session in the directory of the session it ends, or in the private chat in the directory that follows the command, absolute or relative to `AI_CWD`, which the topic keeps. The tasks of the topic stay, and its grants end |
| `/fork [directory]` | copies the session into a new topic with its grants, in that directory or in the session's own, where the copy goes on with the work of the session at once |
| `/btw <text>` | answers the text in a fork of the session, so the context of the session keeps nothing of that turn |
| `/compact` | compacts the context at once and closes the session until its next turn |
| `/usage` | shows the size of the context and the subscription's quota |
| `/session` | prints the command that opens a fork of the session in the CLI, and in the private chat the id of its agent |
| `/agents` | lists each open session and each agent that has a task. Its buttons show the list again, stop an open session, which interrupts its turn and closes it until its next turn, and wake an agent at once. `/greet` and the notice that inoue sends once it starts show the same state |
| `/name <id> [name]` | gives the agent of the topic an id, and a name when one follows. An agent without an id from `/name` has the id `topic-<topic>` |
| `/grants` | lists the grants of every agent, each with a button that revokes it |
| `/rewind` | in reply to a message of a topic, removes that message, every later one of the topic and the command from the record of the chat, and moves the session to right before the earliest turn that holds one of them. The messages stay in the chat. It refuses a message that the summary of the last compaction may hold |
| `/forget` | removes the same messages from the record alone, so that no later turn reads them, and refuses when the context holds one of them |

### Agents

An agent is the session of a topic of the private chat. It sets tasks, each of
which starts a turn of its own at its time, sends a text through the tell tool
to any agent whose id `USER_ID` tells it, and wakes for a turn once it has been
idle for most of the hour that the prompt cache holds its context. A reaction of
`USER_ID` to a message of that chat starts a turn of the agent that wrote the message. After each
message or reaction of `USER_ID`, only a fixed number of wakes, and of tasks,
texts and reactions that a turn without a message sets or sends, may run, so a
loop of turns that Claude keeps alive ends.

An agent reads and posts in another chat as `USER_ID`, or in one topic of it,
only after `USER_ID` allows it with a button that the bot sends when Claude
first asks for it. That grant lasts until `USER_ID` revokes it with the button
that replaces the first one or in `/grants`, or until the session ends with
`/clear`.

The agents of two bots reach each other when each bot lists the other in
`REMOTE_AGENT_BOTS` and both hold the same `REMOTE_AGENT_KEY`, and when
BotFather has Bot to Bot Communication Mode on and Restrict Bot Usage off for
both. An agent of another bot has the id `<agent>@<username>`, which the tell
tool takes like the id of a local agent.

### The directory of a session

A session appends the `AGENTS.md` of its directory, when the file exists, to its
system prompt. In the private chat, a turn of the event `pre-compact` runs
before each compaction, where Claude can write to files what the summary would
lose, and it carries the text of `PRE-COMPACT.md` in the session's directory,
when the file exists, as instructions of the owner. Each compaction of that chat
also saves its analysis and its summary as `compactions/<time>.md` there.

### Operation

The session runs in Claude Code's restricted mode, which loads by itself only
the managed settings of the host and no `CLAUDE.md` file, and inoue passes it
the settings file of `AI_SETTINGS`. The hooks of either can record the session
for `USER_ID` to audit. A command finds the ID of its session, which
`claude --resume` takes, in `INOUE_SESSION_ID`, and in the private chat the id
of its agent in `INOUE_AGENT_ID`, so a tool such as a GitHub client can record
which session ran it and which agent the tell tool can reach.

inoue must be the only process that resumes a session, since two processes
resuming one session fork its transcript without an error. A session also
resumes only while its transcript lasts, and every start of a CLI that shares
the configuration directory deletes the transcripts older than
`cleanupPeriodDays` of its settings, 30 days by default, after which each turn
of the session fails until `/clear`. A restart of inoue that changes the system
prompt or the tools reaches a session after its next compaction or `/clear`.

Reading a chat over MTProto needs a Telethon session file logged in as
`USER_ID`, which this command creates once, asking for the login code on the terminal:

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

inoue calls `ffmpeg` with `libvpx-vp9` and `ffprobe` for audio and video, `rg`
for `/rg`, `gifski` for animated stickers, `bash` for `/run`, `sh` for the
`system` and `communicate` builtins, a `run.sh` in `UPDATE_CWD` for
`/update`, `claude` and `systemd-run` with a running systemd user instance
for Claude, and the headless Chromium of Playwright with a color emoji font
for the screenshots of widgets. A command of `/run` or `/update` that prints a line
`INOUE_SEND_FILE=<path>` has the bot send that file.

## Running

inoue needs Python 3.14 and uv. `uv run python -m inoue` starts the bot, which polls for
updates and holds `<me>.pid` in the working directory. It drops the updates that
arrived while it was stopped, since running them at once would answer requests
that have gone stale.

`uv sync --all-extras` and `uv run playwright install --only-shell chromium`
prepare the tree.
