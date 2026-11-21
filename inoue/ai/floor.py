'''The floor of each channel, which lets one member at a time run a turn about
the messages of the channel, across the bots of `REMOTE_AGENT_BOTS`, so that each
member sees the answers of those before it.

The bot with the smallest id among them keeps the floor of every channel, which
it knows by the chat and the topic of the channel, the same on every bot. A bot
whose members owe turns in a channel asks the keeper for the floor, the keeper
grants it to one of the bots that asked, at random, before the bot that held it
last, the bot gives it to one of its members that owe a turn, at random, and it
gives the floor back once the turn of the member ends.
Each grant waits `GATHER_SECS`, so that the bots that a message reached alike
all ask before the first grant, and the message of a member reaches every bot
before the next member starts.'''

import asyncio
import contextvars
import random
import time

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inoue.log import log

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

# The chat and the topic of a channel.
type Key = tuple[int, int]

# How long a grant waits.
GATHER_SECS = 2
# How long a stop waits for the keeper to answer.
STOP_SECS = 5
# How often and how long apart a bot releases a floor again after the keeper
# failed to answer, since a lost release keeps the other bots out until the
# lease ends.
RELEASE_TRIES = 3
RELEASE_RETRY_SECS = 10
# How often a bot asks again for a floor that it waits for, since the keeper
# forgets the bots that wait when it restarts, and how long a bot gives up the
# keeper after a request for a floor failed.
RETRY_SECS = 5 * 60


@dataclass(slots=True)
class _Floor:
    # The bot that holds the floor, and the one that held it last.
    holder: int | None = None
    last: int | None = None
    # The bots that wait for the floor.
    waiting: set[int] = field(default_factory=set)
    # The grant that waits for the bots to ask, or the one that the keeper
    # hands out.
    handing: asyncio.Handle | asyncio.Task[None] | None = None
    lease: asyncio.TimerHandle | None = None
    # Whether the bot that a grant is on its way to released the floor, since
    # the turn of its member ended before the answer to the grant came.
    released: bool = False


# Grants the floor of a channel to a bot, and returns whether the bot took it.
type Grant = Callable[[int, Key], Awaitable[bool]]


class Keeper:
    '''Keeps the floor of each channel, which it grants through `grant` for
    `lease_secs` at most.'''

    __slots__ = ('_grant', '_lease_secs', '_choose', '_floors')

    def __init__(
        self,
        grant: Grant,
        lease_secs: float,
        choose: Callable[[Sequence[int]], int] = random.choice,
    ):
        self._grant = grant
        self._lease_secs = lease_secs
        self._choose = choose
        self._floors: dict[Key, _Floor] = {}

    def ask(self, bot: int, key: Key, *, wait: bool):
        '''Lets `bot` wait for the floor of the channel `key`, or wait no more
        when `wait` is false. A bot asks only once the turn of its member that
        held the floor has ended, such as after a restart that lost its
        release.'''
        f = self._floors.setdefault(key, _Floor())
        if wait:
            f.waiting.add(bot)
        else:
            f.waiting.discard(bot)
        # A bot that held the floor before its grant came asks only after it
        # gave the floor back.
        if f.holder == bot and f.lease is not None:
            self._free(key, f)
        if f.holder is None and f.handing is None and f.waiting:
            self._hand_soon(key, f)

    def release(self, bot: int, key: Key):
        '''Takes back the floor of the channel `key` that `bot` holds, at once,
        or once the answer to its grant comes.'''
        if (f := self._floors.get(key)) is None or f.holder != bot:
            return
        if f.lease is None:
            f.released = True
        else:
            self._free(key, f)

    def stop(self):
        for f in self._floors.values():
            if f.handing is not None:
                f.handing.cancel()
            if f.lease is not None:
                f.lease.cancel()
        self._floors.clear()

    def _free(self, key: Key, f: _Floor):
        f.holder = None
        if f.lease is not None:
            f.lease.cancel()
            f.lease = None
        if f.waiting and f.handing is None:
            self._hand_soon(key, f)

    def _hand_soon(self, key: Key, f: _Floor):
        '''Grants the floor after `GATHER_SECS`, which also lets the message of
        the member before reach every bot before the next member starts.'''
        # In an empty context, as the timers of the session.
        f.handing = asyncio.get_running_loop().call_later(
            GATHER_SECS, self._hand_out, key, context=contextvars.Context()
        )

    def _hand_out(self, key: Key):
        f = self._floors[key]
        f.handing = asyncio.create_task(self._hand(key, f), context=contextvars.Context())

    async def _hand(self, key: Key, f: _Floor):
        '''Grants the floor to a bot that waits, until a bot takes it.'''
        try:
            while f.waiting:
                # The other bots go before the bot that held the floor last.
                bot = self._choose(sorted(f.waiting - {f.last}) or [*f.waiting])
                f.waiting.discard(bot)
                f.holder = bot
                f.released = False
                taken = await self._granted(bot, key)
                if taken:
                    f.last = bot
                    if not f.released:
                        f.lease = asyncio.get_running_loop().call_later(
                            self._lease_secs, self._expire, key, f, bot
                        )
                        return
                f.holder = None
                if taken:
                    break
        finally:
            f.handing = None
        # The turn of the member ended before the answer to the grant came.
        if f.waiting:
            self._hand_soon(key, f)

    async def _granted(self, bot: int, key: Key) -> bool:
        try:
            return await self._grant(bot, key)
        except ValueError as e:
            log.warning('ai: floor %d/%d: bot %d: %s', *key, bot, e)
        except Exception:
            # The keeper goes on to the other bots.
            log.exception('ai: floor %d/%d: bot %d', *key, bot)
        return False

    def _expire(self, key: Key, f: _Floor, bot: int):
        log.warning('ai: floor %d/%d: lease of bot %d ended', *key, bot)
        f.lease = None
        self._free(key, f)


# The keeper of the floors: lets this bot wait for the floor of a channel, or
# wait no more, and returns whether it answered.
type Ask = Callable[[Key, bool], Awaitable[bool]]
# Releases the floor of a channel, and returns whether the keeper answered.
type Release = Callable[[Key], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class Channel:
    '''How a bot reads and serves one of its channels: `key` is the chat and the
    topic of the channel, `ready` gives the members that owe a turn there and
    run no other, and `hold` gives a member the floor, which its next turn, or
    its running one after a tool call, takes with the messages of the channel,
    and returns the future that the end of that turn resolves.'''

    key: Key
    ready: Callable[[], Sequence[int]]
    hold: Callable[[int], Awaitable[None]]


@dataclass(slots=True)
class _Seeking:
    '''The task that seeks the floor of `channel`.'''

    channel: Channel
    task: asyncio.Task[None] = field(init=False)
    # The grant that the task waits for, which gives the end of the turn that
    # holds the floor, or None when the bot declined it.
    grant: asyncio.Future[Awaitable[None] | None] | None = None


def _reported(task: asyncio.Task[None]):
    if not task.cancelled() and (e := task.exception()) is not None:
        log.error('ai: floor: %r', e, exc_info=e)


class Seekers:
    '''Asks the keeper through `ask` for the floor of each channel whose members
    owe turns, gives it to a member when the keeper grants it, and releases
    the floor through `release` once the turn of the member ends. Without an
    answer of the keeper, the members of this bot take their turns one after
    another without the floor.'''

    __slots__ = ('_ask', '_release', '_choose', '_seeking', '_down', '_stopped', '_unreleased')

    def __init__(
        self,
        ask: Ask,
        release: Release,
        choose: Callable[[Sequence[int]], int] = random.choice,
    ):
        self._ask = ask
        self._release = release
        self._choose = choose
        self._seeking: dict[Key, _Seeking] = {}
        # The time until which the keeper is given up.
        self._down: float = 0
        self._stopped = False
        # The channels whose floors this bot failed to release, which the keeper
        # takes back once the bot asks again.
        self._unreleased: set[Key] = set()

    def seek(self, channel: Channel):
        '''Seeks the floor for the members of `channel` that owe a turn, unless
        a task seeks it already.'''
        if self._stopped or channel.key in self._seeking or not channel.ready():
            return
        s = self._seeking[channel.key] = _Seeking(channel)
        # The task waits for grants long after the update that started it.
        s.task = asyncio.create_task(self._seek(s), context=contextvars.Context())
        s.task.add_done_callback(_reported)

    def granted(self, key: Key) -> bool:
        '''Gives the floor of the channel `key` to one of its members that owe a
        turn, unless none does or no task waits for the floor.'''
        if (s := self._seeking.get(key)) is None or s.grant is None or s.grant.done():
            return False
        if not (members := s.channel.ready()):
            s.grant.set_result(None)
            return False
        s.grant.set_result(s.channel.hold(self._choose(members)))
        return True

    async def stop(self):
        '''Stops seeking, and tells the keeper that this bot waits for no floor
        and holds none, which a keeper that runs takes as the message arrives,
        even while the answer stays out.'''
        self._stopped = True
        seeking = list(self._seeking.values())
        for s in seeking:
            s.task.cancel()
        await asyncio.gather(*(s.task for s in seeking), return_exceptions=True)
        keys = self._unreleased | {s.channel.key for s in seeking}
        await asyncio.gather(
            *(asyncio.wait_for(self._ask(key, False), STOP_SECS) for key in keys),
            return_exceptions=True,
        )

    async def _seek(self, s: _Seeking):
        key = s.channel.key
        try:
            while members := s.channel.ready():
                if time.time() < self._down:
                    held = s.channel.hold(self._choose(members))
                    holds = False
                elif (held := await self._wait(s)) is None:
                    continue
                else:
                    holds = True
                await held
                if holds:
                    await self._give_back(key)
        finally:
            del self._seeking[key]

    async def _give_back(self, key: Key):
        for _ in range(RELEASE_TRIES - 1):
            if await self._release(key):
                return
            await asyncio.sleep(RELEASE_RETRY_SECS)
        if not await self._release(key):
            self._unreleased.add(key)

    async def _wait(self, s: _Seeking) -> Awaitable[None] | None:
        '''The end of the turn that holds the floor that the keeper grants, or
        None once the bot declined a grant, no member waits or the keeper fails
        to answer.'''
        key = s.channel.key
        grant = s.grant = asyncio.get_running_loop().create_future()
        try:
            while not grant.done():
                if not s.channel.ready():
                    if await self._ask(key, False):
                        self._unreleased.discard(key)
                    break
                if not await self._ask(key, True):
                    if not grant.done():
                        self._down = time.time() + RETRY_SECS
                    break
                self._unreleased.discard(key)
                await asyncio.wait({grant}, timeout=RETRY_SECS)
            return grant.result() if grant.done() else None
        finally:
            s.grant = None
