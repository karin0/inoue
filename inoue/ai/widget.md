# Writing a widget

A widget is an HTML page embedded inside a message. The Telegram apps run
only a limited part of HTML, CSS and JavaScript in it, and silently remove the
rest. One section of Telegram's document sums up what a widget can use and
its limits, and this shell command prints it:

    inoue docs widget 'Writing widgets with an LLM'

The other sections are listed after this guide, and the same command prints
each of them by its title, or by its anchor in a link such as
`designing-widgets`.

## The bot's side

- The send tool sends the HTML file at `widget.path` as a widget, and
  `widget.data` becomes its chat state, which the script reads as
  `TelegramWidget.chatData`. The widget has no shared state.
- The edit tool replaces the chat state of a widget of the chat, and so may the
  `widget.on_request` below.
- Without `widget.on_request`, `TelegramWidget.request` rejects every call with
  `NOT_ALLOWED`.
- The send tool sends a widget only to the private chat of the owner with the
  bot, where Telegram keeps it from being forwarded, and only the owner can
  send its requests.
- A later read of the message shows its current `data`, and leaves out its
  HTML.
- The media tool shows a screenshot of the widget in headless Chromium. Unlike
  Telegram, Chromium draws what the widget profile lacks, enforces none of the
  limits, and refuses every request.
- `usage.html` beside this file is the widget of `/usage`, which draws the
  quota and the context of a session from its chat state.

## Pitfalls

The Telegram apps differ from a browser in several cases, for example:

- A grid container whose height comes from `aspect-ratio` keeps its rows as
  tall as their content, so its empty cells have no height. The rows fill a
  container with a `height`, and a cell can take its own height from
  `aspect-ratio` or `padding-top: 100%`.
- An SVG `linearGradient` may be drawn black when its stops take their color
  from `style="stop-color: var(…)"`.

As in a browser, `display` in the CSS of the widget overrides the `hidden`
attribute, an SVG element has no `hidden` property in script, and a round
stroke cap in SVG draws a dot for an arc of length zero.

## Requests

`widget.on_request` is the path of an executable file. The bot runs it in the
directory of the file for each request of the widget, whether or not a turn of
yours is running, so an edit of the file applies from the next request on.

- Its stdin is a JSON object: `request` is the text passed to
  `TelegramWidget.request`, and `data` is the current chat state, or null.
- It should exit with status 0 within 2 seconds, and print a JSON object of
  optional string fields. `data` replaces the chat state, or clears it when
  empty. `result` becomes the `result` of the widget's request. `notify` starts
  a turn of yours with the `event` `widget`.
- The request tool sends a request of yours to the file, where `notify` is
  ignored.
- The bot answers the requests and runs the edits one at a time, so each one
  reads the previous chat state.
- When the file exits with another status, runs longer, prints anything else,
  or Telegram refuses its `data` or its `result`, the request resolves with a
  null `result`, and the chat state stays.
