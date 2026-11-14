# The render language

`render_core/README.md` is the reference of the language. This document records
what its host and its maintainer need beyond it, in `render_core/engine.py`,
`context.py`, `lex.py` and `dsl.lark`.

## The host

A host passes `Engine` a mapping for the variables and its own builtins as
`funcs`. `Engine.render(text)` returns the result as a string and
`Engine.render_value` keeps the value's type. `Engine.errors` collects every
error the run produced, and rendering continues past most of them.

`:=`, `+name` and `-name` hand the write to `setitem_with(key, value, op)` on
that mapping, so the host decides what they do beyond assigning. The base
`Context` assigns, and `python -m render_core.cli` keeps that.

`MAX_GAS` and `MAX_DEPTH` in `engine.py` cap the evaluation steps and the
nesting of a render.

## The grammar

`=` assigns as a statement and tests equality in a condition, and existing
documents depend on both meanings.

A conditional is not an expression because `branch` conflicts with
`assign_or_equal` under LALR. For the same reason a document name must precede
any statement in its block, and lark parses `a ? b; c; d` with the branch
swallowing every following statement, so `BranchNormalizer` puts the extra
statements back outside the branch.
