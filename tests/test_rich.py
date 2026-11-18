import asyncio
import sys

from bot import rich_text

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
