'''Prints the texts that Claude reads from `inoue/ai/`, or their diff between
two trees.

    python -m tools.prompts                 the working tree
    python -m tools.prompts <rev>           from a commit to the working tree
    python -m tools.prompts <rev> <rev>     from a commit to another

The texts are the guides in Markdown, the fields of the tool schemas and each
string of the code that holds words with a space between them or one word
that ends like a sentence, outside the docstrings and the calls of `log`. A
string shows under the function or the name that it belongs to, with each
sentence on a line of its own and each expression of an f-string as its
source.'''

import ast
import difflib
import re
import shutil
import subprocess
import sys

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ROOT = 'inoue/ai'
# Words around a space, where an expression of an f-string may stand for one,
# or one word that ends like a sentence.
_WORDS = re.compile(r'[A-Za-z,.] [A-Za-z`{]|\} [A-Za-z`]|^[A-Z][a-z]+[.!?]$')
_SENTENCE = re.compile(r'(?<=[.?!]) +(?=[A-Z`\[{])')
_HUNK = re.compile(r'@@ -\S+ \+(\d+)')
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


GIT = shutil.which('git') or sys.exit('git is missing.')


def _git(*args: str) -> str:
    # The arguments are the revisions that the caller of this tool gives.
    return subprocess.run((GIT, *args), check=True, capture_output=True, text=True).stdout  # noqa: S603


def _text(node: ast.AST) -> str | None:
    '''The string of a literal, where an f-string keeps its expressions as
    their source.'''
    match node:
        case ast.Constant(value=str(text)):
            return text
        case ast.JoinedStr(values=values):
            return ''.join(
                v.value
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
                else f'{{{ast.unparse(v.value)}}}'
                if isinstance(v, ast.FormattedValue)
                else ast.unparse(v)
                for v in values
            )
    return None


def _is_log(node: ast.AST) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id='log'))):
            return True
    return False


def _is_schema(node: ast.ClassDef) -> bool:
    return any(isinstance(b, ast.Name) and b.id == 'TypedDict' for b in node.bases)


def strings(source: str) -> list[tuple[str, str]]:
    '''The texts of the Python `source`, each with the name that it shows
    under.'''
    found: list[tuple[str, str]] = []

    def walk(node: ast.AST, name: str):
        if isinstance(node, ast.ClassDef) and _is_schema(node):
            fields = [ast.unparse(s) for s in node.body if isinstance(s, ast.AnnAssign)]
            found.append((name, '\n'.join(fields)))
            return
        if (text := _text(node)) is not None:
            if _WORDS.search(text):
                found.append((name, _SENTENCE.sub('\n', text.strip())))
            return
        if _is_log(node):
            return
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, _SCOPES):
            # A description in a decorator shows above the strings of the body.
            children.sort(key=lambda child: child not in node.decorator_list)
        if isinstance(node, (ast.Module, *_SCOPES)) and ast.get_docstring(node) is not None:
            # The docstring is the first statement of the body.
            children.remove(node.body[0])
        for child in children:
            match child:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    walk(child, f'{name}.{child.name}' if name else child.name)
                case ast.Assign(targets=[ast.Name(id=target)]) if not name:
                    walk(child, target)
                case _:
                    walk(child, name)

    walk(ast.parse(source), '')
    return found


def render(files: dict[str, str]) -> list[str]:
    '''The lines of the texts of `files`, which gives the content of each file
    by its path.'''
    lines: list[str] = []
    for path, content in sorted(files.items()):
        if path.endswith('.md'):
            lines += [f'==> {path} <==', '', *content.splitlines(), '']
        elif found := strings(content):
            lines += [f'==> {path} <==', '']
            last = None
            for name, text in found:
                if name != last:
                    lines += [f'### {name or path}', '']
                    last = name
                lines += [*text.splitlines(), '']
    return lines


def located(diff: Iterable[str], after: list[str]) -> Iterator[str]:
    '''The lines of `diff`, where the header of each hunk ends with the file
    and the name that its first line of `after` lies under.'''
    for line in diff:
        if (m := _HUNK.match(line)) is None:
            yield line
            continue
        above = after[: int(m[1])]
        at = max(i for i, a in enumerate(above) if a.startswith('==> '))
        heading = next((a.lstrip('# ') for a in reversed(above[at:]) if a.startswith('#')), None)
        file = above[at][4:-4]
        yield f'{line} {file}' if heading is None else f'{line} {file}: {heading}'


def tree(rev: str | None) -> dict[str, str]:
    '''The files of `ROOT` with texts, in the commit `rev` or in the working
    tree.'''
    if rev is None:
        paths = _git('ls-files', ROOT).splitlines()
    else:
        paths = _git('ls-tree', '-r', '--name-only', rev, ROOT).splitlines()
    return {
        p: Path(p).read_text() if rev is None else _git('show', f'{rev}:{p}')
        for p in paths
        if p.endswith(('.py', '.md'))
    }


def main(revs: list[str]):
    match revs:
        case []:
            sys.stdout.write('\n'.join(render(tree(None))) + '\n')
            return
        case [old]:
            new = None
        case [old, new]:
            pass
        case _:
            sys.exit(__doc__)
    before, after = render(tree(old)), render(tree(new))
    diff = difflib.unified_diff(before, after, old, new or 'working tree', lineterm='', n=2)
    sys.stdout.writelines(f'{line}\n' for line in located(diff, after))


if __name__ == '__main__':
    main(sys.argv[1:])
