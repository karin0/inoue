from ptbcontrib.aiohttp_request import AiohttpRequest
from telegram import Message
from telegram._utils.types import ODVInput
from telegram.request import RequestData

from . import env

# The fields of a rich message that hold what its sender wrote.
RICH_SOURCES = ('markdown', 'html')


class Request(AiohttpRequest):
    '''Hands each message that a Bot API call returns to `Driver.on_sent`, which
    covers every path that sends or edits a message. A rich message carries the
    `markdown` or the `html` of its call beside the blocks that Telegram
    returns, which is the only copy of that source.'''

    __slots__ = ()

    # `on_sent` runs after Telegram has taken the message, where a failure makes
    # the caller send it again.
    async def initialize(self) -> None:
        if not hasattr(env, 'driver'):
            raise RuntimeError('register a Driver before initializing the bot')
        await super().initialize()

    # `do_request` would report an error of `Driver.on_sent` as a network error,
    # which a caller answers by sending again.
    async def _request_wrapper(
        self,
        url: str,
        method: str,
        request_data: RequestData | None = None,
        *timeouts: ODVInput[float],
        **named: ODVInput[float],
    ) -> bytes:
        payload = await super()._request_wrapper(url, method, request_data, *timeouts, **named)
        # A download answers a GET with the bytes of the file.
        if method == 'POST':
            rich = None if request_data is None else request_data.parameters.get('rich_message')
            source = (
                {k: rich[k] for k in RICH_SOURCES if k in rich} if isinstance(rich, dict) else {}
            )
            # `sendMediaGroup` returns a list of messages, and an edit of an
            # inline message returns `true`.
            result = self.parse_json_payload(payload)['result']
            for r in result if isinstance(result, list) else (result,):
                if isinstance(r, dict) and 'chat' in r and 'message_id' in r:
                    if source:
                        r['rich_message'] = r.get('rich_message', {}) | source
                    env.driver.on_sent(Message.de_json(r, None))
        return payload
