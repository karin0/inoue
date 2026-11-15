'''Prints the guide to a topic, the file `<topic>.md` beside this one and the
`requests.md` that the topics share, with the sections of the document of
Telegram about it, or one of these sections:
`docs.py <topic> [<section>]`. `tool_client.py` also runs it isolated, so it
imports only the standard library.'''

import argparse
import http.client
import re
import sys

from dataclasses import dataclass
from pathlib import Path

HOST = 'core.telegram.org'
PATH = '/bots/{}.md'
FETCH_SECS = 20


@dataclass(frozen=True, slots=True)
class Topic:
    # The document of Telegram.
    document: str
    # The sections that the topic cannot use, which leave the list with their
    # subsections. A link of another section still reads them.
    excluded: frozenset[str] = frozenset()


TOPICS = {
    # The bot opens the Mini App and validates its data, and the owner holds
    # the devices.
    'page': Topic(
        'webapps',
        frozenset(
            {
                'Recent changes',
                'Implementing Mini Apps',
                'Serverless',
                'Validating data received via the Mini App',
                'Validating data for Third-Party Use',
                'Adding Bots to the Attachment Menu',
                'Testing Mini Apps',
            }
        ),
    ),
    'widget': Topic('widgets'),
}


@dataclass(frozen=True, slots=True)
class Section:
    level: int
    title: str
    # The lines from the heading to the next heading.
    text: str


def sections(text: str, excluded: frozenset[str]) -> list[Section]:
    '''The sections of the Markdown document `text` without those of `excluded`
    and their subsections.'''
    found: list[tuple[int, str, list[str]]] = []
    fenced = False
    for line in text.splitlines():
        if line.startswith('```'):
            fenced = not fenced
        marks, _, title = line.partition(' ')
        if not fenced and marks and marks.strip('#') == '' and title:
            found.append((len(marks), title.strip(), [line]))
        elif found:
            found[-1][2].append(line)
    kept: list[Section] = []
    # The level of the excluded section that holds the current one.
    under: int | None = None
    for level, title, lines in found:
        if under is not None and level > under:
            continue
        under = level if title in excluded else None
        if under is None:
            kept.append(Section(level, title, '\n'.join(lines).rstrip()))
    return kept


def listed(found: list[Section]) -> str:
    '''The titles of `found`, each indented by its level.'''
    return '\n'.join(f'{'  ' * (s.level - 1)}{s.title}' for s in found)


def anchor(title: str) -> str:
    '''The fragment of a link of the document to its section `title`.'''
    return re.sub(r'[^a-z0-9]+', '-', title.lower().replace("'", '')).strip('-')


def section(found: list[Section], name: str, usage: str) -> str:
    '''The section of `found` whose title or `anchor` is `name`. `usage` is the
    command that lists them.'''
    for s in found:
        if name in (s.title, anchor(s.title)):
            return s.text
    raise SystemExit(f'No section {name!r}. `{usage}` lists the sections.')


def _tilde(path: Path) -> str:
    '''`tilde` of `inoue/text.py`, which this file cannot import.'''
    home = Path.home()
    return f'~/{path.relative_to(home)}' if path.is_relative_to(home) else str(path)


def _trace(source: str):
    '''Writes a line on stderr that gives the source of the output after it,
    like `set -x`.'''
    sys.stdout.flush()
    sys.stderr.write(f'+ {source}\n')


def _fetch(path: str) -> str:
    _trace(f'https://{HOST}{path}')
    connection = http.client.HTTPSConnection(HOST, timeout=FETCH_SECS)
    connection.request('GET', path)
    response = connection.getresponse()
    if response.status != http.client.OK:
        sys.exit(f'{HOST} answered {response.status} {response.reason}.')
    return response.read().decode()


def guides(topic: str) -> tuple[Path, Path]:
    '''The files of the guide to `topic`, whose executable takes requests as
    the second one tells.'''
    return Path(__file__).with_name(f'{topic}.md'), Path(__file__).with_name('requests.md')


def main(command: str, args: list[str]) -> int:
    '''Runs `command`, the name that the usage shows, with `args`.'''
    parser = argparse.ArgumentParser(
        prog=command,
        description="Print the guide to a topic with the sections of Telegram's document about "
        'it, or one of these sections.',
    )
    parser.add_argument('topic', choices=sorted(TOPICS))
    parser.add_argument(
        'section',
        nargs='?',
        help='the title of a section or its anchor in a link',
    )
    parsed = parser.parse_args(args)
    topic = TOPICS[parsed.topic]
    if parsed.section is None:
        # The guide stays readable when Telegram is out of reach.
        for guide in guides(parsed.topic):
            _trace(_tilde(guide))
            sys.stdout.write(f'{guide.read_text()}\n')
        sys.stdout.write("Sections of Telegram's document:\n")
    text = _fetch(PATH.format(topic.document))
    if parsed.section is None:
        sys.stdout.write(f'{listed(sections(text, topic.excluded))}\n')
    else:
        usage = f'{command} {parsed.topic}'
        sys.stdout.write(f'{section(sections(text, frozenset()), parsed.section, usage)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[0]).name, sys.argv[1:]))
