import asyncio

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    from telegram import Message

    from bot import Responder

# Telegram sends each message of an album, and each part of a text that a client
# cuts for its length, as an update of its own, so the parts count as arrived
# once this time passes without another.
GATHER_SECS = 1

type Arrival = tuple[Responder, Message, str]


class Gathering:
    '''Messages with their responders and texts that arrive under one key.'''

    def __init__(self) -> None:
        self._arrivals: dict[Hashable, list[Arrival]] = {}

    def __contains__(self, key: Hashable) -> bool:
        return key in self._arrivals

    def messages(self) -> Iterator[Message]:
        return (m for arrivals in self._arrivals.values() for _, m, _ in arrivals)

    async def add(
        self, key: Hashable, rs: Responder, msg: Message, text: str
    ) -> list[Arrival] | None:
        '''Every message under `key` in the order they were sent, once they have
        arrived, to the call of the last to arrive, and None to the others.'''
        arrivals = self._arrivals.setdefault(key, [])
        arrivals.append(arrival := (rs, msg, text))
        await asyncio.sleep(GATHER_SECS)
        if arrivals[-1] is not arrival:
            return None
        del self._arrivals[key]
        return sorted(arrivals, key=lambda a: a[1].message_id)
