# The render half

This document covers how inoue hosts the render language, in `inoue/render.py`,
`render_ctx.py`, `render_context.py`, `render_bridge.py` and `render_lib.py`.

## Commands as language functions

Commands and the functions of the language share one registry. `@command` puts a `Route` into `bot.dispatch.commands`,
and `Bridge.exec` reaches the same dict through `reroute_cmd`. Before calling,
`Responder.capture` installs a buffer. Each `reply` inside the command still
reaches the chat, and its text is also appended to the buffer and handed back to
the caller as a value. A command written for the chat is therefore callable from
a document with no adaptation.

## Documents and variables

`handle_render_doc` renders a post of `CHAN_ID`, and when the source declares a
name, `db.save_doc` stores it in the `Doc` table under the post's own message
id, which is where the links of `/ls` point.

The mapping that inoue passes to `Engine` is `render_context.OverriddenDict`,
which freezes a key written by `:=`, `+name` or `-name`. `create_data` puts
context values such as `_user_id` and `_chat_id` among the frozen keys before
rendering.

## Trust

`inoue/__main__.py` decides whether an update is handled at all,
`RenderContext.__init__` decides whether a render is trusted, and the `@trusted`
and `@public` marks of `render_bridge.py` decide which builtins each render
reaches. A private message of a bot in `REMOTE_AGENT_BOTS` passes only to
`inoue/ai/remote.py`, which takes it when `REMOTE_AGENT_KEY` signed it.

A document that calls `escalate()` claims that its trusted builtins do the same
thing whoever expanded it. A flag may not name one of the `HOST_KEYS` in
`render.py`, so the context values the host writes, such as `_user_id` and
`_trusted`, are genuine or absent. No mechanical check can verify the rest of
the claim. A taint mark on a visitor value is lost through `str.split`, `+` or
an f-string, and a flag that only selects a branch steers a trusted call without
any visitor value reaching it. A gate that refuses trusted builtins once a
render has both escalated and read callback data also refuses benign documents
and still misses `pm.` names.

Inside the language the names `os` and `sys` are bound to the `Bridge` object,
so source reaching for `os.system` finds the guarded method. simpleeval refuses
attribute names that start with an underscore, which keeps the real modules out
of reach. `evil` evaluates Python with the real `os` and `sys` in scope, which is
one reason it is trusted. The evaluator in `render_core/context.py` sets no
`allowed_attrs`, so a document can read every other attribute of every object it
can name, which is why the fields of `SubDoc` start with an underscore. A public
method added to `Engine`, `SubDoc` or `Bridge` that returns or accepts a callable
would be reachable from documents. A per-type attribute whitelist would close
that, at the cost of breaking every document that reads an attribute of a type
the list omits.
