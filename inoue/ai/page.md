# Writing a page

A page is an HTML file that opens in the Telegram app as the Mini App of the
bot. It runs in a webview, where it reaches the network, takes text input and
may fill the screen. With
`<script src="https://telegram.org/js/telegram-web-app.js"></script>` it gets
`Telegram.WebApp`, which Telegram documents:

    curl -s https://core.telegram.org/bots/webapps.md

## The bot's side

- The page tool publishes the HTML file at `path` and returns its link, which
  the owner follows from a message of yours. A later call with the same `path`
  returns the same link and replaces the `on_request` of the page.
- The bot reads the file each time the page opens, so an edit of the file shows
  at the next opening.
- Only the owner can open a page. Anyone else who follows the link gets an
  error.
- The bot serves only the file of the page, so the page holds its styles,
  scripts and images inline or loads them from the network.
- The bot writes the file with `document.write` into the document that Telegram
  opened, where the scripts of the page run in order.

## Requests

`on_request` is the path of an executable file, which the bot runs in its
directory for each request of the page, while no turn needs to run. The bot
runs the file again for every request, so an edit of the file changes how the
later requests are answered. The page sends a request like this:

    const response = await fetch('request', {
      method: 'POST',
      headers: { Authorization: `tma ${Telegram.WebApp.initData}` },
      body: JSON.stringify(value),
    });
    const { result } = await response.json();

- The stdin of the file is a JSON object. Its `request` is the `value` of the
  page, of at most 1 MiB as JSON. Its `preview` is true for a request from the
  media tool, where `notify` is ignored.
- It should exit with status 0 within 10 seconds, and print a JSON object of
  optional fields. `result` is a JSON value that becomes the `result` of the
  response. `notify` is a string that starts a turn of yours with the `event`
  `page`.
- A page keeps its state in the files that `on_request` reads and writes, which
  your turns read and write too. The bot runs the requests of every page one at
  a time, so each request reads what the one before it wrote.
- With `wait` as true beside `notify`, the response waits until that turn
  ends, with a timeout of 100 seconds. That said, the first call of the
  request tool in the turn produces the `result` of the response and ends the
  wait.
- The request tool sends a request of yours to the file, where `notify` is
  ignored.
- When the file exits with another status, runs longer or prints anything
  else, the response has the status 500 and the owner sees a warning with its
  stderr. Without `on_request`, the response has the status 404.
- The bot accepts the requests of a page for 3 hours after it opens. A later
  request gets the status 401 until the owner opens the page again.
