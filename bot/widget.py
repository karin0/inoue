from telegram import Chat, Message, ReplyParameters, Update, User

from .app import bot

# python-telegram-bot lacks the widgets of Bot API 10.4.


def effective_sender(update: Update) -> User | Chat | None:
    '''The `effective_sender` of `update`, or the sender of its `widget_query`.'''
    if (query := update.api_kwargs.get('widget_query')) is not None:
        return User.de_json(query['from'], None)
    return update.effective_sender


async def send_widget(
    chat_id: int,
    html: str,
    data: str | None,
    caption: str | None,
    *,
    allow_queries: bool,
    message_thread_id: int | None,
    reply_to: int | None,
) -> Message:
    '''Sends a widget of `html` whose chat data is `data`, with `caption` below
    it, in reply to the message `reply_to`. A widget that `allow_queries` may
    send requests to the bot.'''
    return await bot.do_api_request(
        'sendWidget',
        {
            'chat_id': chat_id,
            'message_thread_id': message_thread_id,
            'html': html,
            'chat_data': data,
            'caption': caption,
            'allow_queries': allow_queries,
            'reply_parameters': None
            if reply_to is None
            else ReplyParameters(reply_to, allow_sending_without_reply=True),
        },
        Message,
    )


async def edit_widget_data(chat_id: int, message_id: int, data: str):
    '''Replaces the chat data of the widget of a message, which an empty `data`
    clears.'''
    await bot.do_api_request(
        'editMessageWidgetData', {'chat_id': chat_id, 'message_id': message_id, 'chat_data': data}
    )


async def answer_widget_query(query_id: str, data: str | None):
    '''Answers a request of a widget with `data`, which the widget receives as
    its `result`.'''
    await bot.do_api_request('answerWidgetQuery', {'widget_query_id': query_id, 'data': data})
