# Tools

This document covers the tools of a session and the commands that it runs, in
`inoue/ai/shell.py`, `tool_socket.py`, `tool_client.py`, `chat_tools.py`,
`send.py`, `widgets.py`, `request.py`, `pages.py`, `screenshot.py`,
`transcript.py` and `packs.py`.

The session searches and fetches the web and reads and writes files with
Claude Code's own tools. Its tools of inoue run commands through
`inoue/ai/shell.py`, read and search the chat through `chat_tools.py`, and
through `send.py` send a file of the host, the media of a message, a sticker,
which `packs.py` shows by its pack, a dice or a rich message written in
Markdown, and react to a message with an emoji. The transcript tool searches the
session's own transcript, which keeps the tool results that a compaction leaves
out of the context.

The tools stay the same in every turn, since Claude Code announces in the
context each tool that a session gains or loses. The prompt of a turn outside
the private chat of `USER_ID` with the bot therefore states whether commands run
and files are written in that turn, and the tools refuse the rest.

## Commands

A command also calls the session's other tools of inoue with `inoue <tool>`,
which takes the arguments as a JSON object on its stdin or as its second
argument, so a script passes a tool what it computes, such as the new data of a
widget, and Claude writes only the script. The description of the shell tool
gives only the command, whose `--help` describes the rest, since few commands
call a tool. `inoue/ai/tool_socket.py` reaches each tool through the session's
MCP server like Claude Code, so a call checks its arguments and counts against
the turn in the same way. Claude Code's own tools,
such as the web search, run inside the CLI, where a command cannot call them.

## Widgets and pages

The `AiWidget` table keeps the executable that answers the requests of a widget,
which `inoue/ai/widgets.py` runs like a shell command for each `widget_query`,
so that a request needs no turn. The send tool points Claude to
`inoue/ai/widget.md` for how to write a widget, and the media tool shows one as
a screenshot.

The page tool publishes an HTML file as a page of the main Mini App of the bot,
and points Claude to `inoue/ai/page.md` for how to write one. A link to the Mini
App carries the id of a page in its `startapp`, which reaches inoue in the init
data that Telegram signs. `inoue/ai/page.html` fetches the file of the page
with that data, so that inoue gives a page only to `USER_ID`. The `AiPage` table keeps the file of each page,
the topic whose agent published it and the executable that answers its requests
like those of a widget, and a page keeps its state in the files of that
executable.

## Stickers

The `AiStickerPack` table keeps the packs that Claude saves for every chat, and
`AiStickerNote` keeps the notes that Claude writes about a sticker. Each agent of
the private chat writes only its own note on a sticker and reads the notes of
every agent, so the agents share what a sticker shows while each note tells
whose experience it records. Every other session writes the note of an unknown
author.
