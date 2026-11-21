'''The stop of the bot on SIGINT or SIGTERM, which lets the driver drain while
updates still arrive, since the work that runs may wait for an update, such as
the answer of another bot, and an update that arrives meanwhile may start work
that the driver keeps for its next start.'''

import asyncio
import signal

from typing import TYPE_CHECKING

from . import env, tasks
from .env import log

if TYPE_CHECKING:
    from collections.abc import Callable


class _Stopper:
    __slots__ = ('_stop', '_running', '_draining')

    def __init__(self, stop: Callable[[], None], running: Callable[[], bool]):
        self._stop = stop
        self._running = running
        self._draining = False

    def signaled(self, sig: signal.Signals):
        if not self._running():
            # As the handler of `run_polling`, which stops the start at once.
            raise SystemExit
        if self._draining:
            log.info('%s: still draining', sig.name)
            return
        self._draining = True
        log.info('%s: draining', sig.name)
        tasks.create_task(self._drain())

    async def _drain(self):
        try:
            await env.driver.drain()
        finally:
            self._stop()


def on_signals(stop: Callable[[], None], running: Callable[[], bool]):
    '''Takes SIGINT and SIGTERM over from `Application.run_polling`. While
    `running` holds, the first one lets the driver drain and then calls `stop`,
    and a later one changes nothing. Before that, a signal stops the start at
    once, since `stop` takes effect only on a running application.'''
    stopper = _Stopper(stop, running)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopper.signaled, sig)
