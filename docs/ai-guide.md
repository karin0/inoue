# Claude in inoue

`README.md` tells which messages start a turn of Claude and lists its commands.
This guide covers the rest of what `USER_ID` needs to use and operate it.

## The private chat and other chats

The sessions of the private chat of `USER_ID` with the bot differ from those of
another chat as the table lists, and an agent of guest messages differs from
both as [its section](#agents-of-guest-messages) describes. The last column gives the cause of each
difference, which is a limit of Telegram, the other people who write in the chat
or read its answers, or a choice, since only an agent, which works for `USER_ID`
in a topic of the private chat, needs the feature.

| | Private chat of `USER_ID` | Another chat | Cause |
| --- | --- | --- | --- |
| Directory, until `/clear` gives another | `AI_CWD` | `assets/ai_chats/<chat id>` | others write |
| Shell, written files and files outside the directory | every turn | a turn whose text starts with `!` or `！` | others write |
| Tools that read and post in other chats as `USER_ID`, and the edit and request tools | yes | no | others read |
| Pages of the Mini App | yes | no | choice |
| Widgets | yes | no | Telegram accepts a widget only in a private chat |
| Turn about a reaction of `USER_ID` | yes | no | the bot gets no reaction of a guest chat, and a choice elsewhere |
| `/rewind` and `/forget` | yes | no | they act on the `Message` table |
| `/since` | no | yes | it bounds what a session reads from Telegram |
| Schedule, name and agents tools, the `to` of the send tool, wakes, `/fork`, `/name` and `/isolate` | yes | no | choice |
| Idle session | wakes for a turn each time, until `/agents` stops it | compacts a large context and closes | choice |

## Agents

An agent is the session of a topic of the private chat, or of the guest
messages of a chat after `/name` there, which the last part of this section
describes. The agent of a topic sets tasks, each of
which starts a turn at its time, sends a text or a media to another agent by its
id through the send tool, and wakes for a turn each time it has been idle for
most of the hour that the prompt cache holds its context, until `/agents` stops
it. A reaction of `USER_ID` to a message of that chat starts a turn of the agent
that wrote the message. After each message or reaction of `USER_ID`, only a
fixed number of tasks, texts and reactions that a turn without a message sets or
sends may run, so a loop of turns that Claude keeps alive ends. The bot notifies
`USER_ID` shortly before an agent, or the agents of a channel, run out of them.

An agent reads and posts in another chat as `USER_ID`, or in one topic of it,
only after `USER_ID` allows it with a button that the bot sends when Claude
first asks for it. That grant lasts until `USER_ID` revokes it with the button
that replaces the first one or in `/grants`, or until the session ends with
`/clear`.

A channel lets `USER_ID` talk to several agents, of this bot and of the bots of
`REMOTE_AGENT_BOTS`, in one topic of a supergroup or in a supergroup without
topics, where the bots must be admins. `/join@<bot> <agent>` adds an agent of
the bot `<bot>` and `/leave@<bot> <agent>` removes it. The topic must have no
session and no AI mode, so a channel needs a topic where nobody has talked to
Claude, and it stays a channel after its last agent leaves. Each message of
`USER_ID` there costs a turn of every agent in the channel, unless it replies to
the message of one agent. The agents take these turns one at a time, across the
bots, so each sees what those before it posted. Each agent answers in its own topic of the private
chat, and Claude sends to the channel only through the send tool, so an agent
that forgets to send leaves its answer in its topic alone. After `/discuss`, a
message of an agent starts a turn of every other agent in the channel, so the
agents talk to each other until the channel has used up its fixed number of such
messages, which each message of `USER_ID` there restores. The turns of a channel
allow the shell, so the bots drop the messages of anyone else there, and those
that `USER_ID` sends as an anonymous admin. Be aware that a member of the group
reads what the agents post there, which may include the output of the shell.

The agents of two bots reach each other when each bot lists the other in
`REMOTE_AGENT_BOTS` and both hold the same `REMOTE_AGENT_KEY`, and when
BotFather has Bot to Bot Communication Mode on and Restrict Bot Usage off for
both. An agent of another bot has the id `<agent>@<username>`, which the send
tool takes like the id of a local agent, and the agents tool lists the agents of
every such bot. Be aware that a text or a request for an agent of another bot
fails while that bot is stopped.

### Agents of guest messages

`/name <id> @<bot>` in a chat where the bot answers guest messages, such as a
private chat of `USER_ID` with a user of `VISITOR_USER_IDS`, makes the session of those messages an
agent, which trusts the whole chat: every turn there allows the shell, also the
turn of a visitor who replies to an answer, and the agent reads what everyone
there writes. The shell runs as the user of inoue with its environment, so such
a visitor holds the same power over the host as `USER_ID`, including the
environment of inoue and the Telethon session, which controls the Telegram
account of `USER_ID`. The text of a visitor still instructs no one, and the
system prompt asks Claude not to read or show credentials, change the system or
reach the local network in a turn of a visitor, which a visitor who means to get
around it can defeat. A session that answered before `/name` keeps the system
prompt of a chat without an agent until `/clear` or its next compaction.

The bot is no member of such a chat and posts there only the answer to a guest
message, so the agent has no tasks, wakes, texts of other agents, `notify` of a
page or turns about reactions, and the texts of its `pre-compact` turn reach no
chat. It names itself and publishes pages, and a page of the agent of a private
chat with a visitor opens for that visitor too, while the request of the
visitor tells the `on_request` who sent it. A group takes no `/name`, since the
texts, tasks and wakes of an agent wait in the record, which the bot keeps only
for the private chat and the channels.

## The directory of a session

A session appends the `AGENTS.md` of its directory, when the file exists, to its
system prompt. In the session of an agent, a turn of the event `pre-compact` runs
before each compaction, where Claude can write to files what the summary would
lose, and it carries the text of `PRE-COMPACT.md` in the session's directory,
when the file exists, as instructions of the owner. Each compaction of an agent
also saves its analysis and its summary as `compactions/<time>.md` there.

## Operation

The session runs in Claude Code's restricted mode, which loads by itself only
the managed settings of the host and no `CLAUDE.md` file, and inoue passes it
the settings file of `AI_SETTINGS`. The hooks of either can record the session
for `USER_ID` to audit. A command finds the ID of its session, which
`claude --resume` takes, in `INOUE_SESSION_ID`, and the id of its agent, when
it has one, in `INOUE_AGENT_ID`, so a tool such as a GitHub client can record
which session ran it and which agent the send tool can reach.

inoue must be the only process that resumes a session, since two processes
resuming one session fork its transcript without an error. A session also
resumes only while its transcript lasts, and every start of a CLI that shares
the configuration directory deletes the transcripts older than
`cleanupPeriodDays` of its settings, 30 days by default, after which each turn
of the session fails until `/clear`. A restart of inoue that changes the system
prompt or the tools reaches a session after its next compaction or `/clear`.

Reading a chat over MTProto needs a Telethon session file logged in as
`USER_ID`, which this command creates once, asking for the login code on the
terminal:

    set -a; . ./.env; set +a; uv run python -c "import os; from telethon.sync import TelegramClient; TelegramClient(os.environ['TELETHON_SESSION'], int(os.environ['TELETHON_API_ID']), os.environ['TELETHON_API_HASH']).start()"
