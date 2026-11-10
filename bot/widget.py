from telegram import Message, ReplyParameters

from .app import bot


async def send_widget(
    chat_id: int,
    html: str,
    data: str | None,
    *,
    message_thread_id: int | None,
    reply_to: int | None,
) -> Message:
    '''Sends a widget of `html` whose chat data is `data`, in reply to the
    message `reply_to`.'''
    # python-telegram-bot lacks `sendWidget` of Bot API 10.4.
    return await bot.do_api_request(
        'sendWidget',
        {
            'chat_id': chat_id,
            'message_thread_id': message_thread_id,
            'html': html,
            'chat_data': data,
            'reply_parameters': None
            if reply_to is None
            else ReplyParameters(reply_to, allow_sending_without_reply=True),
        },
        Message,
    )
