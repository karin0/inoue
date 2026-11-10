# Writing a widget

A widget is an HTML page embedded inside a message. Telegram provides
guides for writing one:

    curl -s https://core.telegram.org/bots/widgets.md | sed -n '/^### Writing widgets with an LLM/,/^Then give the model/p'

The rest of the page explains each rule at length.

## The bot's side

- The send tool sends the HTML file at `widget.path` as a static widget, and
  `widget.data` becomes its chat state, which the script reads as
  `TelegramWidget.chatData`. The widget has no shared state, and the bot keeps
  the chat state as it was sent, so the widget always draws that data.
- The widget may not ask the bot, so `TelegramWidget.request` rejects every
  call with `NOT_ALLOWED`.
- The send tool sends a widget only to the private chat of your owner with the
  bot, where Telegram keeps it from being forwarded.
- A later read of the message shows its `data`, and leaves out its HTML.
- `usage.html` beside this file is the widget of `/usage`, which draws the
  quota and the context of a session from its chat state.
