import aiohttp

from telegram import Message
from telegram._utils.types import ODVInput
from telegram.error import NetworkError, TimedOut
from telegram.request import BaseRequest, RequestData

from . import env

# The fields of a rich message that hold what its sender wrote.
RICH_SOURCES = ('markdown', 'html')


class AiohttpRequest(BaseRequest):
    '''Sends the requests of a `Bot` through an aiohttp session that `initialize`
    creates in the running loop, so the object can be built before any loop.
    Each request is bounded by one total timeout, `upload_timeout` when it
    carries files.'''

    __slots__ = ('_pool_size', '_session', '_timeout', '_upload_timeout')

    def __init__(self, pool_size: int, timeout: float, upload_timeout: float | None = None):
        self._pool_size = pool_size
        self._timeout = timeout
        self._upload_timeout = timeout if upload_timeout is None else upload_timeout

    @property
    def read_timeout(self) -> float:
        return self._timeout

    async def initialize(self) -> None:
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=self._pool_size),
            headers={'User-Agent': self.USER_AGENT},
        )

    async def shutdown(self) -> None:
        await self._session.close()

    # `getUpdates` passes its `read_timeout` as the poll period plus
    # `self.read_timeout`, which has to bound the whole request. No caller passes
    # the other timeouts.
    async def do_request(
        self,
        url: str,
        method: str,
        request_data: RequestData | None = None,
        read_timeout: ODVInput[float] = BaseRequest.DEFAULT_NONE,
        write_timeout: ODVInput[float] = BaseRequest.DEFAULT_NONE,
        connect_timeout: ODVInput[float] = BaseRequest.DEFAULT_NONE,
        pool_timeout: ODVInput[float] = BaseRequest.DEFAULT_NONE,
    ) -> tuple[int, bytes]:
        data = None
        total = self._timeout
        if request_data is not None:
            data = aiohttp.FormData(request_data.json_parameters)
            for name, (filename, content, mime) in request_data.multipart_data.items():
                data.add_field(name, content, filename=filename, content_type=mime)
            if request_data.contains_files:
                total = self._upload_timeout
        if isinstance(read_timeout, int | float):
            total = read_timeout
        try:
            async with self._session.request(
                method, url, data=data, timeout=aiohttp.ClientTimeout(total=total)
            ) as res:
                return res.status, await res.read()
        except TimeoutError as e:
            raise TimedOut from e
        except aiohttp.ClientError as e:
            raise NetworkError(f'aiohttp.{type(e).__name__}: {e}') from e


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
