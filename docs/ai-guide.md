# Claude in inoue

`README.md` tells which messages start a turn of Claude and lists its commands.
This guide covers the rest of what `USER_ID` needs to use and operate it.

## The private chat and other chats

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

## Agents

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

## The directory of a session

A session appends the `AGENTS.md` of its directory, when the file exists, to its
system prompt. In the private chat, a turn of the event `pre-compact` runs
before each compaction, where Claude can write to files what the summary would
lose, and it carries the text of `PRE-COMPACT.md` in the session's directory,
when the file exists, as instructions of the owner. Each compaction of that chat
also saves its analysis and its summary as `compactions/<time>.md` there.

## Operation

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
