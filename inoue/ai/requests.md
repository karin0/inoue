The bot runs the file of `on_request` in the directory of the file for each
request, whether or not a turn of yours is running, so an edit of the file
applies from the next request on.

- `notify` in the output of the file starts turns with the `event` `widget` or
  `page`. As a string, it is the `notify` of a turn of yours. As an object, it
  starts a turn of each agent whose id is a key, with the value as the `notify`
  of that turn.
- The request tool can also send a request to the file, where `notify` is
  ignored for the calling agent itself, but still starts the turns of the
  others. The stdin of a request from the request tool also has `agent` as the
  id of that agent. The request tool fails with the stderr of a file that exits
  with another status.
