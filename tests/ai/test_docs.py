import asyncio
import re

import pytest

from claude_agent_sdk import create_sdk_mcp_server

from inoue.ai import docs, tool_socket

EXCLUDED = docs.TOPICS['page'].excluded
DOCUMENT = '''# Mini Apps

Intro.

### Recent changes

#### June 11, 2026

Added a field.

### Initializing Mini Apps

The object.

```
# a comment of the example
```

#### ThemeParams

The colors.

#### Serverless

The endpoints.

### Testing Mini Apps

#### Debug Mode

The inspector.
'''


def test_the_list_leaves_out_the_excluded_sections_and_their_subsections():
    assert docs.listed(docs.sections(DOCUMENT, EXCLUDED)).splitlines() == [
        'Mini Apps',
        '    Initializing Mini Apps',
        '      ThemeParams',
    ]


def test_a_section_runs_from_its_heading_to_the_next_heading():
    section = docs.section(docs.sections(DOCUMENT, EXCLUDED), 'Initializing Mini Apps', '')
    assert section.startswith('### Initializing Mini Apps\n\nThe object.')
    assert section.endswith('# a comment of the example\n```')


@pytest.mark.parametrize(
    ('title', 'anchor'),
    [
        ("The widget's state", 'the-widgets-state'),
        ('Initializing Mini Apps', 'initializing-mini-apps'),
    ],
)
def test_a_link_of_the_document_gives_the_anchor_of_a_section(title: str, anchor: str):
    assert docs.anchor(title) == anchor


def test_a_section_is_read_by_its_anchor():
    found = docs.sections(DOCUMENT, EXCLUDED)
    assert docs.section(found, 'themeparams', '') == docs.section(found, 'ThemeParams', '')


def test_an_absent_section_fails_with_the_command_that_lists_them():
    with pytest.raises(SystemExit, match='`inoue docs page` lists the sections'):
        docs.section(docs.sections(DOCUMENT, EXCLUDED), 'Absent', 'inoue docs page')


async def _run(*args: str) -> tuple[int | None, str, str]:
    '''The status, the stdout and the stderr of the command of a shell with `args`.'''
    server = create_sdk_mcp_server('telegram', tools=[])['instance']
    async with tool_socket.serving(server, lambda _line: None) as directory:
        command = await asyncio.create_subprocess_exec(
            f'{directory}/{tool_socket.COMMAND}',
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await command.communicate()
    return command.returncode, out.decode(), err.decode()


async def test_the_command_of_a_shell_refuses_an_unknown_topic():
    status, _, err = await _run(tool_socket.DOCS, 'absent')
    assert status == 2
    assert f'usage: {tool_socket.COMMAND} {tool_socket.DOCS}' in err
    assert "invalid choice: 'absent'" in err
    assert '{page,widget}' in err


async def test_the_help_of_the_command_tells_of_the_guides():
    _, out, _ = await _run('--help')
    assert f'`{tool_socket.COMMAND} {tool_socket.DOCS}`' in ' '.join(out.split())


@pytest.mark.parametrize('topic', sorted(docs.TOPICS))
def test_a_guide_calls_the_command_with_its_own_topic(topic: str):
    guide = ''.join(g.read_text() for g in docs.guides(topic))
    # The guide to each topic tells how its executable takes requests.
    assert 'starts turns with the `event` `page` or `widget`' in ' '.join(guide.split())
    assert set(re.findall(rf'{tool_socket.COMMAND} {tool_socket.DOCS} (\w+)', guide)) == {topic}
