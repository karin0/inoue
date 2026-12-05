import asyncio
import sys

import pytest

from bot import rich_text
from bot.rich import rich_content

RICH = {
    'blocks': [
        {'type': 'heading', 'text': 'Plan', 'size': 1},
        {
            'type': 'paragraph',
            'text': [
                'Pay ',
                {'type': 'bold', 'text': ['the ', {'type': 'italic', 'text': 'rent'}]},
                ' ',
                {'type': 'mathematical_expression', 'expression': 'a^2'},
                {'type': 'custom_emoji', 'custom_emoji_id': '5', 'alternative_text': '🙂'},
                {'type': 'button', 'button': {'text': 'Done', 'callback_data': 'x'}},
            ],
        },
        {
            'type': 'list',
            'items': [
                {
                    'label': '•',
                    'has_checkbox': True,
                    'blocks': [
                        {'type': 'paragraph', 'text': 'boxes'},
                        {
                            'type': 'list',
                            'items': [
                                {'label': '1.', 'blocks': [{'type': 'paragraph', 'text': 'tape'}]}
                            ],
                        },
                    ],
                }
            ],
        },
        {
            'type': 'table',
            'cells': [
                [{'text': 'Day', 'is_header': True}, {'text': 'Task', 'is_header': True}],
                [{'text': 'Mon'}, {'text': {'type': 'bold', 'text': 'pack'}}],
            ],
        },
        {'type': 'pre', 'text': "print('hi')", 'language': 'python'},
        {'type': 'divider'},
        {
            'type': 'details',
            'summary': 'More',
            'blocks': [{'type': 'blockquote', 'blocks': [{'type': 'paragraph', 'text': 'later'}]}],
        },
        {'type': 'buttons', 'buttons': [{'text': 'Yes', 'callback_data': 'y'}]},
    ]
}


def test_the_text_of_a_rich_message_joins_its_pieces_and_gives_each_block_a_line():
    assert rich_text(RICH) == (
        "Plan\nPay the rent a^2🙂Done\nboxes\ntape\nDay Task\nMon pack\nprint('hi')\n\n"
        'More\nlater\nYes'
    )


# pytest restores the warning filters after it imports a test module, which
# drops the filter that `bot.rich` adds, so the edit runs in a new interpreter.
EDIT = '''
import asyncio
from unittest.mock import AsyncMock, patch

from telegram import Bot

import bot.rich


async def edit():
    with patch.object(Bot, '_post', AsyncMock(return_value=True)):
        await Bot('1:test').do_api_request('editMessageText', {'rich_message': {}})


asyncio.run(edit())
'''


async def test_an_edit_through_do_api_request_raises_no_warning():
    child = await asyncio.create_subprocess_exec(
        sys.executable, '-W', 'error::UserWarning', '-c', EDIT
    )
    assert await asyncio.wait_for(child.wait(), 60) == 0


@pytest.mark.parametrize(
    ('markdown', 'sent'),
    [
        ('所以\n| | A |\n|---|---|\n| x | 1 |', '所以\n\n| | A |\n|---|---|\n| x | 1 |'),
        ('> So:\n> | A |\n> |---|', '> So:\n>\n> | A |\n> |---|'),
        ('- **So:**\n  | A |\n  |---|', '- **So:**\n\n  | A |\n  |---|'),
        ('```a``` b\nSo:\n| A |\n|---|', '```a``` b\nSo:\n\n| A |\n|---|'),
        ('So:\n\n| A |\n| :-: |', 'So:\n\n| A |\n| :-: |'),
        ('# So\n| A |\n|---|', '# So\n\n| A |\n|---|'),
        ('- So\n- | A |\n  |---|', '- So\n- | A |\n  |---|'),
        ('So:\n| A | B |\n|---|', 'So:\n| A | B |\n|---|'),
        ('- ```\n  So:\n  | A |\n  |---|\n  ```', '- ```\n  So:\n  | A |\n  |---|\n  ```'),
    ],
    ids=[
        'after-text',
        'in-quote',
        'in-item',
        'after-code-span',
        'apart',
        'after-heading',
        'own-item',
        'unequal-cells',
        'in-code-block',
    ],
)
def test_a_table_that_interrupts_a_paragraph_goes_out_apart_from_it(markdown: str, sent: str):
    rich = rich_content(markdown).api_kwargs['rich_message']
    assert rich == {'markdown': sent}


@pytest.mark.parametrize(
    ('markdown', 'sent'),
    [
        ('#35 works', '\\#35 works'),
        ('So\n#35 works', 'So\n\\#35 works'),
        ('- #35 works', '- \\#35 works'),
        ('| #35 |\n|---|', '| \\#35 |\n|---|'),
        ('\\#35 works', '\\#35 works'),
        ('# Works', '# Works'),
        ('So #35 works', 'So #35 works'),
        ('`#35` works', '`#35` works'),
        ('```\n#35\n```', '```\n#35\n```'),
    ],
    ids=[
        'first',
        'after-break',
        'in-item',
        'in-cell',
        'escaped',
        'heading',
        'inside-line',
        'in-code-span',
        'in-code-block',
    ],
)
def test_a_hash_that_starts_a_line_of_text_opens_no_heading(markdown: str, sent: str):
    rich = rich_content(markdown).api_kwargs['rich_message']
    assert rich == {'markdown': sent}
