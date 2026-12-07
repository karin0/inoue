# Working on inoue

`README.md` tells how to use, configure and run inoue,
[docs/ai-guide.md](docs/ai-guide.md) is the guide to its Claude half, and
`render_core/README.md` is the reference of its language. The other documents
under `docs/` record the design, each for the code it covers:

- [docs/render_core.md](docs/render_core.md): the interface of the language to
  its host and the constraints behind its irregular rules, in `render_core/`.
- [docs/bot.md](docs/bot.md): the Telegram layer, in `bot/`.
- [docs/render.md](docs/render.md): the commands as functions of the language,
  the saved documents, the variables and the trust of a render, in `inoue/render.py`, `render_ctx.py`,
  `render_context.py`, `render_bridge.py` and `render_lib.py`.
- [docs/ai/turns.md](docs/ai/turns.md): the prompt of a turn and where its
  answer goes, in `inoue/ai/session.py`, `history.py` and `known.py`.
- [docs/ai/sessions.md](docs/ai/sessions.md): the directory, the forks, the idle
  period and the compactions of a session, in `inoue/ai/session.py`.
- [docs/ai/tools.md](docs/ai/tools.md): the tools, the commands, pages, widgets
  and stickers, in `inoue/ai/shell.py`, `tool_socket.py`, `tool_client.py`,
  `docs.py`, `chat_tools.py`, `send.py`, `widgets.py`, `request.py`,
  `notify.py`, `pages.py`, `screenshot.py`, `transcript.py` and `packs.py`.
- [docs/ai/history.md](docs/ai/history.md): the record of the private chat and
  the channels, `/rewind` and `/forget`, in `inoue/ai/mtproto.py`, `history.py`,
  `chat_tools.py` and `known.py`.
- [docs/ai/agents.md](docs/ai/agents.md): ids, the events that wait for turns,
  texts between agents, channels and their floors, the agents of another bot
  and grants, in `inoue/ai/agents.py`, `schedule.py`, `channels.py`,
  `floor.py`, `peers.py` and `remote.py`.

## Layout

Three packages, with imports flowing in one direction.

`render_core/` is the language. It knows nothing about Telegram and runs
standalone through `python -m render_core.cli`.

`bot/` is the Telegram layer. It does not import `inoue`: `bot/env.py` declares
a `Driver` protocol that `inoue/driver.py` implements and registers, which keeps
this deployment's chat ids, database and commands out of `bot/`. A script that
tries `bot/` or the Bot API without `inoue` registers `bot.MemoryDriver()`
instead. `inoue` replies through the protocols of `bot/`.

`inoue/` is everything specific to this bot. Its render half spans five
modules. `render.py` handles commands, buttons and callbacks, `render_ctx.py`
holds one render's execution state and trust level, `render_context.py` holds
the variable mapping and the `pm.` store, `render_bridge.py` is the language's
standard library, and `render_lib.py` provides promises and background tasks.
Its Claude half is the subpackage `inoue/ai/`, and the rest of `inoue/` uses
only the names that `inoue/ai/__init__.py` exports. A new feature belongs in
`inoue/`, where it reaches every entry of `bot/` and the `exec` of documents.
`bot/` keeps importing nothing from `inoue` so that it can become a package of
its own once a second program needs the Telegram layer, and until then every
feature shares the process and the dependencies of inoue.

## Checks

`.github/workflows/ci.yml` runs ruff check, ruff format, pyright and pytest over
the tree. `render_core/test_render.py` covers the language and `tests/` covers
the bot. The BPM detection tests and the tests of the frames that the media tool
shows call `ffmpeg`, the test of animated stickers calls `gifski`, and the tests
of the screenshots of widgets call Chromium.

## The Telegram layer

`inoue` reaches Telegram through the protocols of `bot/`. When a feature needs
what they lack, such as a form of media that an inline message takes, add a
capability to `Responder`, `EditHandle` or `MediaPayload` that every
implementation answers, and let the feature ask before acting. A feature then
tells the kinds of chat and update apart as little as it can, and leaves their
differences to `bot/`, such as joining the replies of a guest answer into one
inline message. Ruff's banned-api rule keeps the concrete responders out of
`inoue`.

## Prompts and tool descriptions

A prompt exists to make Claude act as we expect, so it is judged by the actions
that it leads to rather than by how exactly it describes the code. A statement
that leads Claude to the expected action is right even when it glosses over a
case that the code treats otherwise, and a detail that only makes the prompt
match the code changes no action and stays out.

The agents of the private chat of `USER_ID` run nearly every turn, so a feature
of another chat adds nothing to their prompts, such as a role that only
appears elsewhere, and as little as it can to the code that their sessions run.

The prompts give Claude the facts that it cannot learn otherwise, such as what
each field of a turn means and where each text goes. A prompt may also caution
about a fact that Claude could work out but is likely to overlook while acting.
Where a way of acting usually works better, a prompt may suggest it with the
fact that makes it better, and leaves the choice to Claude. A limit lives in the
tools where it can, such as the shell tool that refuses a turn whose `shell` is
false, so the prompts state only the limits that no tool holds: which texts
instruct Claude, and what a turn in a shared chat may read or show. A mistake
that Claude makes is fixed with the fact or the capability that it lacked.

Each tool description states only how to call the tool and what the call does,
and leaves to Claude when to call it and to the result what the result holds.
Claude sees only the prompts, the tool schemas and the results, so a description
names each thing as Claude meets it there, and leaves out how the bot works
behind it, such as the buttons that `USER_ID` presses, the forms of an id and the
branches of the code.

Everything that Claude reads from the bot counts as a prompt here, including
the tool descriptions and schemas, the tool results and the error messages. A
path in a prompt goes through `tilde` of `inoue/text.py`, which writes the home
directory as `~`.
Check every change to them against this section repeatedly, and report its diff
to the user. `uv run python -m tools.prompts <rev> <rev>` prints the diff of
these texts between two commits, and with one `<rev>` up to the working tree.

## Tests

The task lifecycle of the render half in `render_bridge.py`, `render_ctx.py` and
`render.py`, such as the preemption through `TASK_GROUPS`, the `task_policy` of a
context and the edits and errors that `_task_done` flushes once, holds invariants
that the code does not show. Test it like `render_core`, by running a small
document through the bridge with a fake responder.
