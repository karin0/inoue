from telegram import InlineKeyboardButton


def disabled_button(text: str) -> InlineKeyboardButton:
    '''A button that does nothing when pressed.'''
    # python-telegram-bot lacks `disabled` of Bot API 10.3.
    return InlineKeyboardButton(text, api_kwargs={'disabled': {}})
