The bot runs the file of `on_request` in the directory of the file for each
request, whether or not a turn of yours is running, so an edit of the file
applies from the next request on.

- `notify` in the output of the file starts turns with the `event` `page` or
  `widget`. As a string, it is the `notify` of a turn of yours. As an object, it
  starts a turn of each agent whose id is a key, with the value as the `notify`
  of that turn.
- The stdin of a request sent from the page or the widget has `from`, the
  Telegram account of the user as in a message, with `id`, `name` and `role`.
- The request tool can also send a request to the file, where `notify` is
  ignored for the calling agent itself, but still starts the turns of the
  others. The stdin of a request from the request tool also has `agent` as the
  id of that agent. The request tool fails with the stderr of a file that exits
  with another status.
- The file can call the tools with `inoue <tool>` as you do in a shell
  command, except the edit, media and request tools. Be aware that a call
  with no arguments from the command line reads them from stdin, which may
  hold the incoming request, so use `inoue <tool> '{}'` to pass none. A call
  that starts a turn takes one of `turns_left` as in an unattended turn, even
  for a request triggered by the owner.
