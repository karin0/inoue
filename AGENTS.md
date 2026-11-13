# Working on inoue

`README.md` describes the design. This file holds the rules for changing it.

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

The prompts give Claude the facts that it cannot learn otherwise, such as what
each field of a turn means and where each text goes. Where a way of acting
usually works better, a prompt may suggest it with the fact that makes it
better, and leaves the choice to Claude. A limit lives in the tools where it
can, such as the shell tool that refuses a turn whose `shell` is false, so the
prompts state only the limits that no tool holds: which texts instruct Claude,
and what a turn in a shared chat may read or show. A mistake that Claude makes
is fixed with the fact or the capability that it lacked.

Each tool description states only how to call the tool and what the call does,
and leaves to Claude when to call it and to the result what the result holds.
Claude sees only the prompts, the tool schemas and the results, so a description
names each thing as Claude meets it there, and leaves out how the bot works
behind it, such as the buttons that `USER_ID` presses, the forms of an id and the
branches of the code.

Everything that Claude reads from the bot counts as a prompt here, including
the tool descriptions and schemas, the tool results and the error messages.
Check every change to them against this section repeatedly, and report its diff
to the user.

## Tests

The task lifecycle of the render half in `render_bridge.py`, `render_ctx.py` and
`render.py`, such as the preemption through `TASK_GROUPS`, the `task_policy` of a
context and the edits and errors that `_task_done` flushes once, holds invariants
that the code does not show. Test it like `render_core`, by running a small
document through the bridge with a fake responder.
