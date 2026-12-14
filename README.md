# inoue

A personal Telegram bot built around one idea: a message is a display that a
program rewrites in place. A command replies once and then keeps editing that
reply, so streamed subprocess output, a paged log viewer and a turn-based game
are the same mechanism seen from different angles.

The text of such a message comes from a template, which is ordinary text with
code embedded in it, in a language of this repository's own, documented in
`render_core/README.md`. Sending `/render <source>` renders it, the result becomes
the message text, inline buttons become its input, and per-message state
persists across button presses. `examples/redirect_hook.m` is a document that
pipes text through an external command and reports the timings of each stage.

The closest analogy is a creative workshop inside a chat window. Its works are
documents, published by posting them to the channel, and commands, each one
function whose parameter annotations tell `Route` what to pass in. Works build
on each other, and the analogy stops at authorship, since `USER_ID` is the only
author.

## Documents

A document is a named template. Posting one to `CHAN_ID`, as `USER_ID` or as the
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

    /render exec('/voice ' + btoa(8434178615911931332)).then({ r ↦ edit_message(r) });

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
`GROUP_ID`, when the sender is a bot of `REMOTE_AGENT_BOTS` in its private chat
with inoue or in a channel of agents, which `/join` makes of a topic of a
supergroup, or when the sender is listed in `VISITOR_USER_IDS` outside a channel
of agents. The sender of a callback query is whoever pressed the button, so
under a post of the channel only the buttons that `USER_ID` presses work. inoue
drops every other update with a warning. It drops a message of another bot in a
group outside a channel of agents silently, since Bot to Bot Communication Mode,
which `REMOTE_AGENT_BOTS` needs, delivers every such message while inoue is an
admin of the group or has Group Privacy Mode off. An update from a chat in
`IGNORE_CHAT_IDS` is dropped silently before any of these checks.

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

## Commands

`USER_ID` sends every command, and a visitor sends those that the last column
marks.

| Command | | Visitors |
| --- | --- | --- |
| `/render` | renders a document or a text | yes |
| `/ls`, `/rm` | list the documents that match keywords, and delete documents by name | |
| `/submit` | publishes a file of `DOC_OVERRIDE_DIR` as a document | |
| `/def` | defines, deletes or lists custom commands | |
| `/yt`, `/yta`, `/ytn` | download a video from a link, as a video, as audio or as a video note, and show the status of the download unless `s` follows the link | yes |
| `/voice` | converts media or a link to a voice message | yes |
| `/sticker` | converts between images and stickers, removes the background of an image after `rembg`, and scales a small image up to the side of 512 px that a sticker set needs after `512` | yes |
| `/merge` | merges media messages into an album | yes |
| `/save`, `/playlist` | save the replied media to the playlist, and list the saved media | |
| `/play` | plays a saved media, or a random one | yes |
| `/rg`, `/rg0`, `/rg2`, `/rg4` | search the files of the directory `RG_CWD` with that suffix, where `/rg` equals `/rg4` | |
| `/run`, `/update` | run a shell command, and the update script of `UPDATE_CWD`, on the host | |
| `/fetch` | sends a file of the host | |
| `/md` | sends the text after the command as a rich message of markdown, joined with the parts that a client cuts a long text into, and folds a text longer than a phone screen into a quotation that opens on a tap | yes |
| `/sort` | sorts a list of numbers | yes |
| `/greet` | shows a greeting and the statistics of the database | |
| `/whoami` | shows the Telegram user of the sender | yes |
| `/help` | shows the help | yes |
| `/start` | shows the help | |

## Claude

inoue answers the messages of `USER_ID`, and the replies of visitors to its
answers, with Claude Code through claude-agent-sdk, on the subscription that the
system `claude` is logged in with. `/ai` turns the answering on or off for the
current chat or topic.

| Chat | Messages that start a turn |
| --- | --- |
| A chat that the bot is no member of | a guest message, which mentions the bot or replies to an answer |
| The private chat with the bot, after `/ai` | every message with text or content, such as media, a location or a poll |
| A supergroup or its topic, after `/ai` | a message that mentions the bot or replies to it |
| A channel of agents, after `/join` | every message with text or content, which starts a turn of each agent in the channel, one at a time across the bots, or only of the agent whose message it replies to |

Commands keep their usual handling, and so does a guest message that asks for a
conversion with a bare mention, a URL alone or followed by `q`, `s` or `voice`, the
parameters of a voice conversion, or the words `rembg` and `512` of `/sticker`. An edit of a message starts no
turn.

A user of `VISITOR_USER_IDS` starts a turn in a guest message of a private chat
with `USER_ID` or of a supergroup, or in a supergroup or topic after `/ai`, by
replying to an answer with text or content, or with a text that asks for no
conversion. Such a text that replies to no answer starts a turn in a guest
message only while `USER_ID` has a session there, which the first answer to a
guest message of `USER_ID` starts and `/clear` ends. The turn runs in the
session of `USER_ID` there, and allows what `!` allows below only in a chat that
`/name` made an agent, where every turn allows it, even when its text does not
start with `!`. In a private chat, a visitor starts a turn only when the
`TELETHON_*` variables are set.

A message that arrives while a turn runs joins that turn after its next tool
call. A turn in a copy of the session, such as one of `/btw`, and a turn that
calls no more tools leave the message to the next turn, which takes every
message that waits and answers the first, and the bot marks each message that
the turn running at its arrival left with a 👾 reaction. Outside the private
chat, a message that starts with `!` never shares a turn with one that does
not, the messages are answered in the order they arrived, and a guest message
takes a turn of its own. A
message of the private chat that a crash of inoue interrupted gets its turn
once inoue starts again.

A text of Claude that fails with a flood wait or a network error is sent again,
which may post it twice, and the turn goes on without a text that Telegram
refuses. A text that Claude writes in Markdown goes out as a rich message, or as
plain text when Telegram refuses the rich message.

A turn that fails shows its error on the status message of the message that it
answers. A turn without one, such as a wake or a task, shows it in a message of
its topic.

Claude searches and fetches the web, reads and searches the chat, reads and
writes files, runs commands, sends a file of the host, the media of a message, a
sticker or a dice, and reacts to a message with an emoji.

In a chat other than the private chat and the channels of agents, Claude runs
commands, writes files and fetches a web page at an address that is not public,
such as one of the local network, only in a turn whose text starts with `!` or
`！`, or in every turn after `/name` made the guest messages of the chat an
agent.
`USER_ID` should start a message with either only after reading what that turn
can reach, because text that others wrote in the chat, or that a visitor wrote
earlier in the session, could otherwise make the session act on the machine.
The system prompt there asks Claude to leave secret values, file paths and other
private details out of an answer that `USER_ID` did not ask to show, and nothing
else keeps a later turn of a visitor from showing what a turn after `!` read.

### Commands

| Command | |
| --- | --- |
| `/ai` | turns the answering on or off for the chat or topic |
| `/clear [directory]` | starts a new session in the directory of the session it ends, or in the directory that follows the command, absolute or relative to `AI_CWD`, which the topic keeps. The tasks of the topic stay, and its grants end |
| `/fork [directory]` | copies the session into a new topic with its grants and its sticker notes, in that directory or in the session's own, where the copy goes on with the work of the session at once |
| `/btw <text>` | answers the text in a fork of the session, so the context of the session keeps nothing of that turn |
| `/compact` | compacts the context at once |
| `/usage` | shows the size of the context and the subscription's quota |
| `/session` | prints the command that opens a fork of the session in the CLI, and the id of its agent when it has one |
| `/agents` | lists each open session and each agent that has a task, a message or a reaction waiting for its turn, with buttons that stop an open session, which interrupts its turn, and wake an agent at once |
| `/name <id> [name]` | gives the agent of the topic an id, and a name when one follows. An agent without an id from `/name` has the id `topic-<topic>`. In a guest message, `/name <id> @<bot>` makes the guest messages of the chat an agent, whose every turn allows what `!` allows below, also the turn of a visitor, as [docs/ai-guide.md](docs/ai-guide.md#agents-of-guest-messages) describes. In a channel, `/name <id>` gives the channel an id on each bot, or on one bot with `/name@<bot>` |
| `/join@<bot> <id>` | adds the agent with that id to the channel of the topic, a topic of a supergroup without a session or AI mode, or the supergroup itself without topics |
| `/leave@<bot> <id>` | removes the agent from the channel of the topic, which stays a channel without members |
| `/discuss` | toggles on each bot whether a message of an agent in the channel starts a turn of each other agent of that bot in it, and `/discuss@<bot>` toggles it on one bot |
| `/grants` | lists the grants of every agent, each with a button that revokes it |
| `/cancel <id>` | cancels the task with that id, which `/agents` lists, unless its turn has started |
| `/rewind` | in reply to a message of a topic of the private chat, removes that message, every later one of the topic and the command from the record of the chat, and moves the session to right before the earliest turn that holds one of them. The messages stay in the chat. It refuses a message that the summary of the last compaction may hold |
| `/forget` | removes from the record alone those of the same messages that the context lacks, so that no later turn reads them, and keeps those that the context holds |
| `/since` | in a chat other than the private chat and the channels, in reply to a message, makes that message the earliest one that the sessions of the chat read, and `/since all` lets them read all of it again. Claude learns of neither, and the context of a session keeps what it has read until `/clear` |

[docs/ai-guide.md](docs/ai-guide.md) covers how the sessions of the private chat
differ from those of other chats, the agents, the files that a session reads
from its directory, and the operation of the sessions.

## Configuration

Every value is read from the environment when inoue starts, and a missing
required one crashes startup. Concrete values live in a gitignored `.env`. Once
started, inoue keeps only the variables of the user's paths, locale and session
bus in its environment, so no process it starts, such as a command or Claude
Code with its hooks, inherits a secret. Claude Code and the commands of its shell
tool also get each variable `AI_ENV_<NAME>` as `<NAME>`, such as a
`GIT_CONFIG_GLOBAL` of their own, while the other processes of inoue do not,
other than a `CLAUDE_CONFIG_DIR`, which inoue takes to read the transcripts of
Claude Code. These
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
| `MEDIA_STAGING_CHAT_ID` | chat where media is uploaded to obtain a file id, and where `/md` sends a long text to obtain the blocks that it folds |

| Optional | |
| --- | --- |
| `DB_FILE` | SQLite path, `<me>.db` in the working directory by default. inoue keeps it in the WAL mode, where the latest commits may still lie in `<path>-wal`, so back it up with `sqlite3 <path> '.backup <copy>'` rather than by copying the file |
| `LOG_THREAD_ID`, `MEDIA_STAGING_MESSAGE_THREAD_ID` | forum topic ids for the notifications sent to `USER_ID` and for the staging chat |
| `VISITOR_USER_IDS`, `IGNORE_CHAT_IDS` | comma-separated id lists of visitors and of chats to ignore |
| `REMOTE_AGENT_BOTS` | comma-separated usernames of the bots whose agents exchange texts with the agents of this one and share its channels. Every bot must list the same bots besides itself, since the bot with the smallest id among them lets the members of every bot answer in a channel one at a time |
| `REMOTE_AGENT_KEY` | the secret that these bots share with this one to sign those texts, required with `REMOTE_AGENT_BOTS` |
| `TRUSTED_IDS` | comma-separated ids of the other chats of `USER_ID`. Their command menus list every command, as those of `USER_ID`, `GROUP_ID` and `MEDIA_STAGING_CHAT_ID` do, where a group shows the menu to its admins. Telegram refuses a command menu for a channel, so none of these chats may be a channel |
| `ALLOWED_VISITOR_DOC_PREFIXES` | document name prefixes a visitor may expand |
| `DOC_OVERRIDE_DIR`, `DOC_SEARCH_PATH` | file lookup for documents, the second colon-separated |
| `RG_CWD`, `UPDATE_CWD` | working directories for `/rg` and `/update` |
| `AI_CWD` | directory that Claude's sessions and commands of the private chat of `USER_ID` run in, absolute or relative to inoue's, which enables Claude |
| `AI_SETTINGS` | a Claude Code settings file for every session, such as its hooks |
| `AI_PAGE_LISTEN` | `<host>:<port>` where inoue serves the main Mini App of the bot, which lets Claude publish pages. BotFather sets the URL of the main Mini App, an HTTPS address whose requests a reverse proxy forwards there |
| `AI_STATUS_COMMAND` | a command that inoue runs whenever the quota changes, with the quota on its stdin as the `session_id` and `rate_limits` of the status line input of Claude Code, since the CLI draws no status line for a session of the SDK |
| `TELETHON_SESSION`, `TELETHON_API_ID`, `TELETHON_API_HASH` | the Telethon session file and the API credentials from my.telegram.org, all three letting Claude read the chats other than the private chat of `USER_ID`, read the profiles of senders in every chat, and post in other chats as `USER_ID`, and letting a visitor start a turn in a private chat with `USER_ID` |
| `YT_DLP_COOKIE_FILE` | cookies for yt-dlp |
| `BILIBILI_CDN_HOST` | the host that yt-dlp downloads every stream of Bilibili from, such as `upos-sz-mirrorcosov.bilivideo.com`, in place of the host that Bilibili assigns |
| `MOTTO_FILE`, `SENTENCES_BUNDLE_DIR`, `HITOKOTO_TYPES`, `HITOKOTO_BANNED` | sources for `/greet` and `hitokoto()` |
| `LOG_FILTER_WORDS` | space-separated substrings that drop a log record at INFO or below |
| `LOCAL_SERVER`, `LOCAL_MODE` | a self-hosted Bot API server and its `--local` mode, which raises the upload limit from 50 MB to 2000 MB |
| `DEBUG`, `TRACE`, `TRACE_QUIET` | the first two take `1` and raise the logging of inoue's own code and of claude-agent-sdk to that level, while the other dependencies log from WARNING up, `TRACE` also traces the engine, and `TRACE_QUIET=1` trims that trace |

A module named `conf` on the import path must define `handle_help`, which
replaces the default `/help`. inoue imports it at startup, and an error in the
import stops inoue from starting.

## External programs

inoue calls `ffmpeg` with `libvpx-vp9` and `ffprobe` for audio and video, `rg`
for `/rg`, `gifski` for animated stickers, `bash` for `/run`, `sh` for the
`system` and `communicate` builtins, a `run.sh` in `UPDATE_CWD` for
`/update`, `claude` and `systemd-run` with a running systemd user instance
for Claude, and the headless Chromium of Playwright with a color emoji font
for the screenshots of widgets. yt-dlp runs `deno` to extract YouTube, and
without it a download from YouTube may miss some formats. A command of `/run`
or `/update` that prints a line
`INOUE_SEND_FILE=<path>` has the bot send that file.

## Running

inoue needs Python 3.14 and uv. `uv run python -m inoue` starts the bot, which polls for
updates and holds a lock on `<me>.pid` in the working directory. It drops the updates that
arrived while it was stopped, since running them at once would answer requests
that have gone stale.

SIGINT or SIGTERM stops inoue once the turns of Claude that run have ended, and
the messages of the private chat that arrive meanwhile and that no running turn
takes get their turns once it starts again, while a message of another chat gets an error, since the stop
would lose it. A service manager must send the signal to inoue alone, since the
Claude Code processes of those turns have to outlive it, as systemd does with
`KillMode=mixed`, and must allow a stop as long as a turn may take.

`uv sync --all-extras` and `uv run playwright install --only-shell chromium`
prepare the tree.

`uv run python -m inoue.yt_download <link>` downloads a video into the working
directory at its best quality. It takes the link, the bare ID or the text with a
link that `/yt` takes, and shares the settings of yt-dlp with `/yt`,
including `YT_DLP_COOKIE_FILE` and `BILIBILI_CDN_HOST` from its environment, but
skips the size limit and the conversion to mp4 that Telegram needs, and reads no
other variable. uv does not install inoue into its environment, so a download
into another directory runs
`PYTHONPATH=<tree> <tree>/.venv/bin/python -m inoue.yt_download <link>` there.
