'''Calls a tool of the session over the socket of its shell command:
`tool_client.py <socket> <command> <tool>`, where `<command>` is the name that
the usage shows. `docs` in the place of the tool prints a guide with `docs.py`
beside this file.'''

import argparse
import base64
import json
import mimetypes
import os
import runpy
import socket
import sys
import tempfile


def main() -> int:
    path, command, *args = sys.argv[1:]
    if args[:1] == ['docs']:
        # The interpreter runs isolated, without the directory of this file in
        # its path.
        docs = runpy.run_path(os.path.join(os.path.dirname(__file__), 'docs.py'))
        return docs['main'](f'{command} docs', args[1:])
    parser = argparse.ArgumentParser(
        prog=command,
        description='Call a tool with a JSON object as its arguments.',
        epilog='The text of the result, and the path of a file that holds each image of it, '
        'go to stdout, or to stderr with the exit status 1 when the tool fails. '
        f'`{command} docs` is no tool, and prints the guides to pages and widgets.',
    )
    parser.add_argument('tool', help='the name of the tool after the prefix of its server')
    parser.add_argument(
        'arguments',
        nargs='?',
        help='the JSON object, which is read from stdin by default, where an empty stdin '
        'gives no arguments',
    )
    parsed = parser.parse_args(args)
    name = parsed.tool
    text = sys.stdin.read() if parsed.arguments is None else parsed.arguments
    arguments = json.loads(text) if text.strip() else {}
    if not isinstance(arguments, dict):
        sys.exit('The arguments must be a JSON object.')
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(path)
        s.sendall(json.dumps({'tool': name, 'arguments': arguments}).encode() + b'\n')
        with s.makefile('rb') as f:
            line = f.readline()
    if not line:
        sys.exit('The call ended without a result.')
    result = json.loads(line)
    out = sys.stderr if result['isError'] else sys.stdout
    for block in result['content']:
        match block:
            case {'type': 'text', 'text': str(text)}:
                print(text, file=out)
            case {'type': 'image', 'data': str(data), 'mimeType': str(mime)}:
                fd, image = tempfile.mkstemp(suffix=mimetypes.guess_extension(mime) or '')
                with os.fdopen(fd, 'wb') as f:
                    f.write(base64.b64decode(data))
                print(image, file=out)
            case _:
                print(json.dumps(block, ensure_ascii=False), file=out)
    return 1 if result['isError'] else 0


if __name__ == '__main__':
    sys.exit(main())
