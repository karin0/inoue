# Writing a page

A page is an HTML file that opens in the Telegram app as the Mini App of the
bot. It runs in a webview, where it reaches the network, takes text input and
may fill the screen. With
`<script src="https://telegram.org/js/telegram-web-app.js"></script>` it gets
`Telegram.WebApp`. The sections of Telegram's document about it are listed
after this guide, and this shell command prints one section by its title, or
by its anchor in a link such as `themeparams`:

    inoue docs page 'Initializing Mini Apps'

## The bot's side

- The page tool publishes the HTML file at `path` and returns its link, which
  the owner follows from a message of yours. A later call with the same `path`
  returns the same link and replaces the `on_request` of the page.
- The bot reads the file each time the page opens, so an edit of the file shows
  at the next opening.
- Only the owner, or a visitor in your chat, can open a page. Anyone else who
  follows the link gets an error.
- The bot serves only the file of the page, so the page holds its styles,
  scripts and images inline or loads them from the network.
- The bot writes the file with `document.write` into the document that Telegram
  opened, where the scripts of the page run in order.

## Requests

`on_request` is the path of an executable file, which answers the requests
that the page sends like this:

    const response = await fetch('request', {
      method: 'POST',
      headers: { Authorization: `tma ${Telegram.WebApp.initData}` },
      body: JSON.stringify(value),
    });
    const { result } = await response.json();

- The stdin of the file is a JSON object. Its `request` is the `value` that
  the page sent, of at most 1 MiB as JSON. Its `preview` is true for a request
  from the media tool, where `notify` is ignored.
- It should exit with status 0 within 10 seconds, and print a JSON object of
  optional fields. `result` is a JSON value that becomes the `result` of the
  response.
- A page can keep its state in the files that `on_request` reads and writes,
  which your turns can read and write too. The bot runs the requests of every
  page one at a time, so each request reads what the one before it wrote.
- With `wait` as true, the response waits until an agent sends the page a
  request with the request tool, and has the `result` of that request. An
  output with `notify` starts turns, and when all of them end while the
  response still waits, it has the `result` of that output. The wait has
  a timeout of 100 seconds, after which the response has the status 504.
- When the file exits with another status, runs longer, prints anything else
  or gives `notify` a bad agent id, the response has the status 500. Without
  `on_request`, the response has the status 404.
- The bot accepts the requests of a page for 3 hours after it opens. A later
  request gets the status 401 until the page opens again.
