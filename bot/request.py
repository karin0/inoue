from ptbcontrib.aiohttp_request import AiohttpRequest
from telegram import Message

from . import env


class Request(AiohttpRequest):
    '''Hands each message that a Bot API call returns to `Driver.on_sent`, which
    covers every path that sends or edits a message.'''

    __slots__ = ()

    @staticmethod
    def parse_json_payload(payload: bytes) -> dict[str, object]:
        data = AiohttpRequest.parse_json_payload(payload)
        # A failed call returns no `result`, `sendMediaGroup` returns a list of
        # messages, and an edit of an inline message returns `true`.
        result = data.get('result')
        for r in result if isinstance(result, list) else (result,):
            if isinstance(r, dict) and 'chat' in r and 'message_id' in r:
                env.driver.on_sent(Message.de_json(r, None))
        return data
