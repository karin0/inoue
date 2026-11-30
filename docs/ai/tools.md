# Tools

This document covers the tools of a session and the commands that it runs, in
`inoue/ai/shell.py`, `tool_socket.py`, `tool_client.py`, `docs.py`,
`chat_tools.py`, `send.py`, `widgets.py`, `request.py`, `notify.py`,
`pages.py`, `screenshot.py`, `transcript.py` and `packs.py`.

The session searches and fetches the web and reads and writes files with
Claude Code's own tools. The tools of inoue run commands through
`inoue/ai/shell.py`, read and search the chat through `chat_tools.py`, and
through `send.py` send a file of the host, the media of a message, a sticker,
which `packs.py` shows by its pack, or a dice, and react to a message with an
emoji. The transcript tool searches the
session's own transcript, which keeps the tool results that a compaction leaves
out of the context.

The tools stay the same in every turn, since Claude Code keeps the tool
definitions of a session until its next compaction, as
[sessions.md](sessions.md) describes. The prompt of a turn outside
the private chat of `USER_ID` with the bot therefore states whether commands run
and files are written in that turn, and the tools refuse the rest. A web fetch
in a turn that allows no commands reaches only public addresses, since Claude
Code fetches from the machine of inoue, which reaches its loopback and its local
network. A hook resolves the host before the fetch, so whoever controls the DNS
of a public host can still lead a fetch to a private address: the address may
change after the hook resolves it, as in DNS rebinding, and Claude Code follows
a redirect that only adds or drops `www.` without calling the hook again. A
limit in the network cannot do better, since one CLI runs the turns that allow
commands and those that do not.

## Commands

A command also calls the other tools of inoue with `inoue <tool>`,
which takes the arguments as a JSON object on its stdin or as its second
argument, so a script passes a tool what it computes, such as the new data of a
widget, and Claude writes only the script. The description of the shell tool
gives only the command, whose `--help` describes the rest, since few commands
call a tool. `inoue/ai/tool_socket.py` reaches each tool through the session's
MCP server like Claude Code, so a call checks its arguments and counts against
the turn in the same way. Claude Code's own tools, such as the web search, run
inside the CLI, where a command cannot call them.

`inoue docs <topic>` prints the guide to pages or to widgets,
`inoue/ai/<topic>.md`, so that the description of a tool gives Claude a command
that is the same in every installation. After the guide it lists the sections
of the document of Telegram about the topic, and prints one section by its
title or by its anchor in a link, so that Claude reads only the sections that
it needs. It fetches the document on each call, and `inoue/ai/docs.py` keeps
for each topic the sections that it cannot use, which leave the list. Before
the guide and the document it writes their path and address on stderr, which
tell Claude the source of each and where the files that a guide refers to lie.
It is a part of the client and no tool, since a tool would add its description
to the context of every session. `python inoue/ai/docs.py <topic>` runs it
outside a session.

## Pages and widgets

The `AiWidget` table keeps the executable that answers the requests of a widget,
which `inoue/ai/widgets.py` runs like a shell command for each `widget_query`,
so that a request needs no turn. The send tool points Claude to
`inoue/ai/widget.md` for how to write a widget, and the media tool shows one as
a screenshot.

The page tool publishes an HTML file as a page of the main Mini App of the bot,
and points Claude to `inoue/ai/page.md` for how to write one. A link to the Mini
App carries the id of a page in its `startapp`, which reaches inoue in the init
data that Telegram signs. `inoue/ai/page.html` fetches the file of the page
with that data, so that inoue gives a page only to `USER_ID`, and a page of the
agent of a private chat of `USER_ID` with a visitor also to that visitor, whose
id is the id of that chat. The executable of a page reads from the same data who
sent a request, since a page that a visitor opens may let only `USER_ID` act. The `AiPage` table
keeps the file of each page, the topic whose agent published it and the executable that answers its requests
like those of a widget, and a page keeps its state in the files of that
executable.

The turns that the `notify` of an executable starts count against no limit of
an agent, since most of them follow a request of `USER_ID`. For the requests
of agents, `inoue/ai/notify.py` keeps one count for each page and widget, since
a count for each agent would stop the agents whose turns only the requests of
other agents start.

The executable calls the tools of the agent that owns its page or widget with
`inoue <tool>` like a command, whoever sent the request, so the code of one
agent cannot act with the tools of another. The session of that agent serves
its own MCP server to the executable, since the limits of the send, schedule and
react tools live in the session, where a second server would need a copy of
them. A turn of the session may run at the same time, so a call of the
executable reads its caller from a context variable that the session sets while
the executable runs, and a turn keeps its caller in the session, where a message
that joins the turn changes it.

The caller of an executable sends to the topic in reply to no message and
counts as a turn without a message of `USER_ID`, so the count that ends a loop
of turns also ends a loop that an executable keeps alive. The executable runs
outside a sandbox with the environment of the bot, so a list of allowed tools
would protect nothing, and it alone decides what a screenshot may do. The
pages share one lock and the widgets another, which inoue holds while an
executable runs, so the edit, request and media tools, which take these locks,
fail for an executable. A turn that the `notify` of the executable starts can
call them.

A page learns of the request of an agent from the response to a request of its
own, which the `wait` of the executable holds until an agent sends one. A
WebSocket or an event stream would tell the page no more, since inoue learns
of a change behind a page only from a request. It would need a heartbeat
under a proxy that closes idle connections, a handshake for the init data,
which such a connection cannot send in a header, and the code of the
connection in every page.

The request tool tells an agent only that its request was sent, and the
`result` of the executable goes to the page or the widget alone. The executable
writes `result` for a reader that keeps only the latest one, so it often puts
the whole state there, while every `result` that an agent got would stay in
its context, where n requests would cost n copies of that state.

## Stickers

The `AiStickerPack` table keeps the packs that Claude saves for every chat, and
`AiStickerNote` keeps the notes that Claude writes about a sticker. Each agent of
the private chat writes only its own note on a sticker and reads the notes of
every agent, so the agents share what a sticker shows while each note shows
its author. Every other session writes the note of an unknown
author. An isolated agent reads only its own note, as
[agents.md](agents.md) describes.
