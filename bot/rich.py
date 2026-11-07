from telegram import Message, ReplyParameters

from .app import bot


async def send_rich(
    chat_id: int, markdown: str, *, message_thread_id: int | None, reply_to: int | None
) -> Message:
    '''Sends a rich message of `markdown`, in reply to the message `reply_to`.'''
    # python-telegram-bot lacks `sendRichMessage` of Bot API 10.1.
    return await bot.do_api_request(
        'sendRichMessage',
        {
            'chat_id': chat_id,
            'message_thread_id': message_thread_id,
            'rich_message': {'markdown': markdown},
            'reply_parameters': None
            if reply_to is None
            else ReplyParameters(reply_to, allow_sending_without_reply=True),
        },
        Message,
    )
