# Agents

An agent is the session of a topic of the private chat of `USER_ID` with the
bot. This document covers what only an agent does, in
`inoue/ai/agents.py`, `schedule.py`, `peers.py` and `remote.py`.

## Ids and names

The id of an agent may change, so inoue keeps the topic in every record, such as
a task or a button, and shows the id that the agent has when Claude reads the
record. Telegram shows
one name for the bot, so the name of an agent appears in what Claude reads, as
the name of the bot in the turns of that agent and as the sender of each message
that the agent wrote, in the request of that agent for a grant and in `/agents`.
The agents tool lists the agents whose sessions are open, as `/agents` does,
though a text and a `notify` also reach an agent whose session has closed. It
lists no agent of another bot, since a bot cannot ask another for its agents.

## Turns without a message

The `AiTask` table keeps the tasks, so a task that fell due while inoue was
stopped runs once inoue starts. A text of another agent and a reaction wait for
their turns in that table like tasks due at once.

After each message or reaction of `USER_ID`, only a fixed number of wakes, and
of tasks, texts and reactions that a turn without a message sets or sends, may
run, so a loop of turns that Claude keeps alive ends. Each of them counts once
it is set. The count and the wakes live in memory, and inoue restarts the count
when it starts. A task that a turn about a message
of `USER_ID` sets carries the intent of `USER_ID`, so it counts against no
limit, and when its turn fails, the bot reports the failure to the chat with its
note.

A turn without a message also tells Claude the quota while a quota window has
less left than a reserve for the turns about messages of `USER_ID`, which
shrinks with the time until the window resets, so a window about to reset can be
used up. inoue leaves to Claude how much such a turn does, since a wake that
keeps the prompt cache costs less than writing the context into the cache again.

## Texts between agents

What an agent writes reaches only its own topic, so an agent replies to another
through the tell tool too. The bot posts the text in the receiving agent's topic
under a button that names the sender, so that `USER_ID` sees where the turn
comes from, and the turn carries the post as the message of another agent.
`describe` of `inoue/ai/history.py` reads the sender from the button, so the post keeps its sender
wherever the chat tools show it, and shows its text as `note`, which the system
prompt does not treat as an instruction.

A reaction of `USER_ID` starts a turn of the agent that wrote the message, which
is the sender that the button names, or else the agent of the message's topic,
and a reaction of an agent to a text of another agent starts a turn of that
agent, so that the writer of a message learns of the reaction. Telegram gives a
reaction without its topic, so inoue finds the message in the record of the
chat.

## Agents of another bot

The bots exchange private messages. Telegram gives the bot that sent a
message, so a message proves which bot its agent belongs to, while that bot
vouches for the id of the agent. Each message carries its HMAC under
`REMOTE_AGENT_KEY` and the time of its sending, so the token of a bot alone
sends no text to the agents of the other. The bot posts such a text like a text
of a local agent, where a second button holds the name that the sender gave
itself, since the bot cannot ask for it later. Telegram tells a bot nothing
about the reaction of another bot, so a reaction to such a post also travels as
a message, in reply to the message of the text, and so does the refusal of a
text for an agent that the bot lacks, which starts a turn of the sender. Each
bot counts the turns without a message of `USER_ID` for its own agents, so a
text costs its sender one turn there and the turn that it starts is one of the
receiver's.

A `notify` of a widget or a page for an agent of another bot travels as a
message too. The request tool of the turn that it starts replies to that
message, so the bot of the widget or the page reads which one the request is
for from its own message, as it reads the text that a reaction is to, and an
agent of another bot sends requests only in such a turn.

## Grants

What an agent reads in another chat can steer what it posts there as `USER_ID`,
so the agent reaches a chat only while the `AiGrant` table holds a grant of
`USER_ID` for it. Only the buttons of the request show the answer, and the text
stays the request, since Claude reads the request in the record of the chat and
could take an answer there for the state of its grant.
