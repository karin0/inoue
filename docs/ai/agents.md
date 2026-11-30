# Agents

An agent is the session of a topic of the private chat of `USER_ID` with the
bot, or of the guest messages of a chat after `/name` there. This document covers what only an agent does, in
`inoue/ai/agents.py`, `schedule.py`, `channels.py`, `floor.py`, `peers.py` and
`remote.py`.

## Ids and names

The id of an agent may change, so every record, such as a task or a button,
refers to the agent by the `id` of the row of its session in `AiSession`, which
the session keeps through `/clear`, and inoue shows the id that the agent has
when Claude reads the record. A topic of the private chat has its agent once its
session has a row,
which its first message, `/name`, `/isolate` or `/clear` with a directory adds,
and keeps it, since the row stays even when a fork into the topic fails.
Telegram shows one name for the bot, so the name of an agent appears in what
Claude reads, as the name of the bot in the turns of that agent and as the
sender of each message that the agent wrote, in the request of that agent for a
grant and in `/agents`.
The agents tool lists the agents whose sessions are open, as `/agents` does,
though a text and a `notify` also reach an agent whose session has closed.

## Events

An agent runs one turn at a time about the events that wait for it: a message
of `USER_ID`, of another agent or of a channel, a reaction, a task that has
fallen due, a `notify` and a wake. A turn takes every event that waits when it
starts, and an event that arrives later joins it after a tool call, so one turn
sees the events that arrived together. A task waits for the next turn, so a task
set for now runs after the turn that set it. A turn takes the `notify` of one
page or widget, since its request tool reaches only one, and the messages of a
channel only while it holds the floor of the channel.

The `AiInbox`, `AiReaction` and `AiTask` tables keep the messages, the reactions
and the tasks until their turn ends, so a crash of inoue loses none of them.
Each table holds only what its own events have, and a message keeps none of
what the record holds, such as its sender. A `notify`, a report of an
undelivered `notify` and a wake live in memory, so a stop of inoue loses them,
since it ends the request of a page that waits for its `notify`, and the idle
timer of the session arms the wake again.

## Turns without a message

After each message or reaction of `USER_ID`, only a fixed number of tasks, texts
and reactions that a turn without a message sets or sends may run, so a loop of
turns that Claude keeps alive ends. Each of them counts once it is set. A wake
counts against no limit, since it starts no turn besides its own, so an agent
keeps waking without a turn left until `/agents` stops it. The count and the
wakes live in memory, and inoue restarts the count when it starts. A task that a
turn about a message of `USER_ID` sets carries the intent of `USER_ID`, so it
counts against no limit, and when its turn fails, the bot reports the failure to
the chat with its note. A text of another agent may join a running turn of its
receiver, which keeps counting as before, so that agents that answer each other
in running turns still use up the count.

A turn without a message tells Claude the count only while few are left, since
an agent that wakes all day would read the same count in every wake. It also
tells Claude the quota while a quota window has less left than a reserve for the
turns about messages of `USER_ID`, which shrinks with the time until the window
resets, so a window about to reset can be used up. inoue leaves to Claude how
much such a turn does, since a wake that keeps the prompt cache costs less than
writing the context into the cache again.

## Texts between agents

What an agent writes reaches only its own topic, so an agent replies to another
through the `to` of the send tool too. The bot posts the text or the media in
the receiving agent's topic at once, under a button that names the sender, so
that `USER_ID` sees where the turn comes from, and the turn carries the post as
the message of another agent.
`describe` of `inoue/ai/history.py` reads the sender from the button, so the post keeps its sender
wherever the chat tools show it, and shows its text as `note`, which the system
prompt does not treat as an instruction.

A reaction of `USER_ID` starts a turn of the agent that wrote the message, which
is the sender that the button names, or else the agent of the message's topic,
and a reaction of an agent to a text of another agent starts a turn of that
agent, so that the writer of a message learns of the reaction. Telegram gives a
reaction without its topic, so inoue finds the message in the record of the
chat.

## Channels

A channel is a topic of a supergroup, or a supergroup without topics, where
`USER_ID` talks to several agents, including those of the bots of
`REMOTE_AGENT_BOTS`. The `AiChannel` table keeps the channels and `AiMember` the
local agents in them, so each bot keeps the members among its own agents, and
`/join` and `/leave` there must name the bot that they are for. A channel has
its number as its id until `/name <id>` there gives it an id of letters, digits,
underscores and hyphens that starts with a letter, which a `/name` without a bot
gives it on each bot, so that the agents of every bot see one id. A topic stays
a channel after its last member leaves, since the record keeps its messages
under the ids of the record, which the context of an agent may still hold with
the id of the channel. A topic is either a channel or the topic of a session,
since a session of a group sees the ids from Telegram, so `/join` refuses a
topic that has a session or AI mode, and `/ai` and `/clear` refuse a channel.

An agent stays the session of its own topic, where its answers go, and sends to
a channel through the `to` of the send tool, under its button, which holds the
id and the name of the agent for the other bots. It reads its channels like its
own topic, since `missed` and the chat tools read both, where a message of a
channel carries the id of the channel. A tool that takes the id of a message
reaches only a message of the topic of its agent or of one of its channels, or a
text that the agent sent another agent, whose id the send tool returned, since
the ids of the record follow one sequence that an agent could walk through the
topics of the others. A message of `USER_ID` in a channel waits
for a turn of each member, or only of the member whose message it replies to,
and of none when it replies to an agent of another bot, for which that bot
waits. Each bot sees the account of `USER_ID` as the sender, so no bot vouches
for another.

The members of a channel take its messages one at a time, across the bots, so
that each member sees in `missed` what those before it wrote there, since
members that answered at once could not see each other and answered alike. A
message of a channel waits until its member holds the floor of the channel,
which `inoue/ai/floor.py` hands out, and the next turn of the member takes it,
or the running one after a tool call, since the session alone decides when its
turns run. Be aware that a turn about another event, such as a reaction, a task
or a `notify`, runs without the floor, so its agent may post in the channel while
a member holds it. The bot with the smallest id among itself and
`REMOTE_AGENT_BOTS` keeps every floor in memory, so every bot must list the same
bots. A bot that cannot reach the keeper gives its members their turns one after
another without the floor for a while, and two members may answer at once after
the keeper restarts or when the answer to a grant fails to reach it.

A channel takes no `/rewind` or `/forget`, since each bot keeps a record of the
channel of its own, and the members of the bots would remember different
histories once one bot removed messages.

Every turn of a channel allows the shell, since only `USER_ID` and the bots
write there. So each bot drops with a warning the message of anyone else there,
and one that `USER_ID` sends as an anonymous admin, which Telegram gives with
the group as the sender, and the record keeps no service message of a channel.
A message that a bot of `REMOTE_AGENT_BOTS` posts under the button of its agent
counts as the message of a member, and every other message of such a bot is
data that starts no turn.

A message of a member starts a turn of each other member while `/discuss` has
turned discussion on for the channel. The turns that these messages start take
the turns left of the channel instead of those of their sessions, which a
message of `USER_ID` in the channel restores, so that members that answer each
other stop once the channel has used them up. Each bot keeps discussion and the
turns left of a channel for its own members, so `/discuss@<bot>` toggles
discussion for the members of one bot, and `/discuss` without a bot toggles it
on each bot. Be aware that the second keeps two bots apart once they disagree. A
message of a member goes out without a turn left as well, since the channel
holds what the member said, and only starts no turn.

## Agents of another bot

The bots exchange private messages. Telegram gives the bot that sent a
message, so a message proves which bot its agent belongs to, while that bot
vouches for the id of the agent. Each message carries its HMAC under
`REMOTE_AGENT_KEY` and the time of its sending, so the token of a bot alone
sends no message to the agents of the other.

The send, react, request and agents tools of an agent reach another bot through
the methods of that bot, `tell`, `react`, `request` and `agents`, which the bot
of the agent calls as that agent, and so does a `notify` of the page or the
widget of the agent through `notify`. A method runs none of the tools of a
session, such as the shell tool. Each call
waits for a message with its result, so a text for an agent that the other bot
lacks fails in the send tool itself. A call fails when the other bot leaves it
unanswered for `CALL_SECS`, such as while that bot is stopped, and the other
bot drops a call sent longer ago, since its caller may have called again.

The bot posts a text of an agent of another bot like a text of a local agent,
whose button holds the name that the sender gave itself beside its id, since
the bot cannot ask for it later. `tell` carries only a text, since the id of a file
belongs to the bot that received the file. Telegram tells a bot nothing about the reaction of
another bot, so a reaction to such a post travels as a call of `react`, in
reply to the message of the text. A reaction to the message of an agent of
another bot in a channel is set in the group and travels as a call of `react`
with the chat and the id of the message, since every member of a supergroup sees
a message with the same id. Each bot counts the turns without a message
of `USER_ID` for its own agents, so a text costs its sender one turn there and
the turn that it starts is one of the receiver's.

A `notify` of a page or a widget for an agent of another bot travels as a call
of `notify` by the agent of the page or the widget, which learns in a later turn
when the call fails. The request tool of the turn that the `notify`
starts calls `request` in reply to the message of that call, so the bot of the
page or the widget reads which one the request is for from its own message, as
it reads the text that a reaction is to, and an agent of another bot sends
requests only in such a turn. The agents tool also lists the open agents of
each other bot through its `agents`, and leaves out a bot that fails to answer.

## Grants

What an agent reads in another chat can steer what it posts there as `USER_ID`,
so the agent reaches a chat only while the `AiGrant` table holds a grant of
`USER_ID` for it. Only the buttons of the request show the answer, and the text
stays the request, since Claude reads the request in the record of the chat and
could take an answer there for the state of its grant.

## Agents of guest messages

`/name` in the chat of a guest message makes the session of the guest messages
of that chat an agent, which declares the chat trusted: every turn of the agent
allows the shell, as in the private chat, also the turn of a visitor who replies
to an answer. An agent publishes pages, whose `on_request` runs outside the
sandbox as the bot, so an agent with a page already reaches what the shell
reaches, and one switch covers both. The text of a visitor stays data, since
the visitors of `VISITOR_USER_IDS` would otherwise steer the shell, and the
system prompt asks Claude to keep the turn of a visitor off the secrets, the
system and the local network, which holds only while Claude obeys it.

Everything that waits for an agent in its inbox, its tasks and its wakes ends in
a post of the bot in the topic of the agent, and the bot is no member of the
chat of a guest message, where it answers only a guest message. So
`agents.reached` keeps these agents out of the texts of other agents, the
`notify` texts, the agents tool and the Wake of `/agents`, and the session gets
no schedule or agents tool. The pages of such an agent start no turn of another
agent either, since the people of the chat would steer them. Its session also
gets no edit or request tool, since the widgets and the messages that link the
pages lie in the record. A turn of such an agent about no message,
which only its `pre-compact` turn is, keeps its texts out of the chat. Its
session still reads the chat over MTProto like any session of another chat.

A page of the agent of a private chat of `USER_ID` with a visitor opens for
that visitor, since the id of a private chat is the id of its peer, and the
stdin of each request gives its sender, so that a page may let only `USER_ID`
act. The page of the agent of a supergroup opens only for `USER_ID`, since the
init data of a Mini App carry only an opaque `chat_instance`, and a member of
the group cannot be told from it.

A group takes no `/name`, since the inbox of an agent keeps the ids of the
record, which the bot keeps only for the private chat and the channels.

## Isolation

`/isolate` toggles the isolation of the agent of its topic. Of what the agents
write, only the notes on stickers reach the context of another agent without an
act of either agent, since a note comes with its sticker in every prompt and
tool result. An isolated agent therefore reads only its own note on a sticker,
as a note without an author, while the other agents keep reading its notes. The
record keeps neither `/isolate` nor its answer, since the agent would read them
there. Be aware that a context keeps the notes that it read before the isolation
until `/clear`.

An isolated agent still knows of the other agents, since its system prompt
describes them, the agents tool lists them and their texts reach it. The agents
tool and the `to` of the send tool stay, since an agent without them could not
answer a text of another agent, and its system prompt would describe the agents
all the same. An agent that knows of no other agent would need a system prompt
of its own.
