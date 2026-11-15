from tools.prompts import located, render, strings

SOURCE = """
'''A docstring of the module.'''

GUIDE = f'''A turn starts here. It runs {COMMAND} \\
in a shell.'''
KEY = 'chat_data'


class Args(TypedDict):
    '''The arguments of the tool.'''

    path: str
    frames: NotRequired[int]


def tool(args):
    '''Sends the file of a path.'''
    log.info('tool: sent %s to the chat', args)
    if not args:
        raise ValueError('No file at ' f'{tilde(path)}.')

    @decorate('Send the file at `path`.')
    def inner():
        if args:
            return error('A page has no frames.')
        return {'text': 'Sent.', 'note': f'Removed {name}.', 'key': f'{a} {b}', 'kind': 'Document'}
"""


def test_the_strings_of_a_source_are_those_with_words_outside_docstrings_and_logs():
    assert strings(SOURCE) == [
        ('GUIDE', 'A turn starts here.\nIt runs {COMMAND} in a shell.'),
        ('Args', 'path: str\nframes: NotRequired[int]'),
        ('tool', 'No file at {tilde(path)}.'),
        ('tool.inner', 'Send the file at `path`.'),
        ('tool.inner', 'A page has no frames.'),
        ('tool.inner', 'Sent.'),
        ('tool.inner', 'Removed {name}.'),
    ]


def test_the_texts_of_a_tree_hold_its_guides_and_the_strings_of_its_code():
    files = {'b.py': "A = 'One text.'\nB = 'Another text.'", 'a.md': '# A guide', 'c.py': 'A = 1'}
    assert render(files) == [
        '==> a.md <==',
        '',
        '# A guide',
        '',
        '==> b.py <==',
        '',
        '### A',
        '',
        'One text.',
        '',
        '### B',
        '',
        'Another text.',
        '',
    ]


def test_the_header_of_a_hunk_tells_its_file_and_the_name_above_it():
    after = ['==> a.md <==', '', '# A guide', '', '## Requests', 'a', '==> b.py <==', '', 'b']
    diff = ['--- a', '+++ b', '@@ -1,2 +6,1 @@', '+a', '@@ -5 +9,1 @@', '+b']
    assert list(located(diff, after)) == [
        '--- a',
        '+++ b',
        '@@ -1,2 +6,1 @@ a.md: Requests',
        '+a',
        '@@ -5 +9,1 @@ b.py',
        '+b',
    ]
