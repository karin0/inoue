# Writing a widget

A widget is an HTML page embedded inside a message. Telegram provides
guides for writing one:

    curl -s https://core.telegram.org/bots/widgets.md | sed -n '/^### Writing widgets with an LLM/,/^Then give the model/p'

The rest of the page explains each rule at length.

## The bot's side

- The send tool sends the HTML file at `widget.path` as a widget, and
  `widget.data` becomes its chat state, which the script reads as
  `TelegramWidget.chatData`. The widget has no shared state.
- The edit tool replaces the chat state of a widget of the chat, and so may the
  `widget.on_request` below.
- Without `widget.on_request`, `TelegramWidget.request` rejects every call with
  `NOT_ALLOWED`.
- The send tool sends a widget only to the private chat of your owner with the
  bot, where Telegram keeps it from being forwarded, and only your owner can
  send its requests.
- A later read of the message shows its current `data`, and leaves out its
  HTML.
- The media tool shows a screenshot of the widget in headless Chromium. Unlike
  Telegram, Chromium draws what the widget profile lacks, enforces none of the
  limits, and refuses every request.
- `usage.html` beside this file is the widget of `/usage`, which draws the
  quota and the context of a session from its chat state.

## Requests

`widget.on_request` is the path of an executable file, which the bot runs in
its directory for each request of the widget, while no turn needs to run. The
bot runs the file again for every request, so an edit of the file changes how
the later requests are answered.

- Its stdin is a JSON object: `request` is the text passed to
  `TelegramWidget.request`, and `data` is the current chat state, or null.
- It must exit with status 0 within 2 seconds, and print a JSON object of
  optional string fields. `data` replaces the chat state, or clears it when
  empty. `result` becomes the `result` of the widget's request. `notify` starts
  a turn of yours with the `event` `widget`.
- The bot answers the requests and runs the edits one at a time, so each one
  reads the previous chat state.
- When the file fails, prints anything else, or Telegram refuses its `data` or
  its `result`, the request resolves with a null `result`, the chat state stays,
  and your owner sees a warning with its stderr.
