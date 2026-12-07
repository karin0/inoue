'''The floor of each channel, which lets one member at a time run a turn about
the messages of the channel, across the bots of `REMOTE_AGENT_BOTS`, so that each
member sees the answers of those before it.

The bot with the smallest id among them keeps the floor of every channel, which
it knows by the chat and the topic of the channel, the same on every bot. A bot
whose members owe turns in a channel asks the keeper for the floor with those
members and the earliest message that each owes there, the keeper grants it to
one of the members that owe the earliest message, at random, before the member
that held it last, so that a member that owes a turn again waits for those that
still owe one, and each member has the same chance whichever bot runs it, the
bot gives it to that member, and it gives the floor back once the turn of the
member ends.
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
    from collections.abc import Awaitable, Callable, Iterable, Sequence

# The chat and the topic of a channel.
type Key = tuple[int, int]
# A member of a channel: its bot and its agent there.
type Member = tuple[int, int]
# An agent of a bot that owes a turn in a channel, with the id that Telegram gave
# the earliest message of the channel that it owes, which every bot sees alike.
type Owing = tuple[int, int]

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
# forgets the members that wait when it restarts, and how long a bot gives up the
# keeper after a request for a floor failed.
RETRY_SECS = 5 * 60


@dataclass(slots=True)
class _Floor:
    # The member that holds the floor, and the one that held it last.
    holder: Member | None = None
    last: Member | None = None
    # The members that wait for the floor, each with the earliest message that
    # it owes.
    waiting: dict[Member, int] = field(default_factory=dict)
    # The grant that waits for the bots to ask, or the one that the keeper
    # hands out.
    handing: asyncio.Handle | asyncio.Task[None] | None = None
    lease: asyncio.TimerHandle | None = None
    # Whether the bot that a grant is on its way to released the floor, since
    # the turn of its member ended before the answer to the grant came.
    released: bool = False


# Grants the floor of a channel to a member, and returns whether its bot gave
# the floor to it.
type Grant = Callable[[Member, Key], Awaitable[bool]]


class Keeper:
    '''Keeps the floor of each channel, which it grants through `grant` for
    `lease_secs` at most.'''

    __slots__ = ('_grant', '_lease_secs', '_choose', '_floors')

    def __init__(
        self,
        grant: Grant,
        lease_secs: float,
        choose: Callable[[Sequence[Member]], Member] = random.choice,
    ):
        self._grant = grant
        self._lease_secs = lease_secs
        self._choose = choose
        self._floors: dict[Key, _Floor] = {}

    def ask(self, bot: int, key: Key, members: Sequence[Owing]):
        '''Lets the `members` of `bot` wait for the floor of the channel `key`,
        in place of those of `bot` that waited before. A bot asks only while
        it holds no floor of the channel, and takes no grant while its ask is on
        its way, so the floor of a bot that asks goes back, such as after a
        restart that lost its release.'''
        f = self._floors.setdefault(key, _Floor())
        f.waiting = {w: n for w, n in f.waiting.items() if w[0] != bot} | {
            (bot, m): since for m, since in members
        }
        # A bot that held the floor before its grant came asks only after it
        # gave the floor back.
        if f.holder is not None and f.holder[0] == bot and f.lease is not None:
            self._free(key, f)
        if f.holder is None and f.handing is None and f.waiting:
            self._hand_soon(key, f)

    def release(self, bot: int, key: Key):
        '''Takes back the floor of the channel `key` that `bot` holds, at once,
        or once the answer to its grant comes.'''
        if (f := self._floors.get(key)) is None or f.holder is None or f.holder[0] != bot:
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
        '''Grants the floor to a member that waits, until the bot of one gives
        it to the member.'''
        try:
            while f.waiting:
                alike = _earliest(f.waiting.items())
                member = self._choose([m for m in alike if m != f.last] or alike)
                del f.waiting[member]
                f.holder = member
                f.released = False
                taken = await self._granted(member, key)
                if taken:
                    f.last = member
                    if not f.released:
                        f.lease = asyncio.get_running_loop().call_later(
                            self._lease_secs, self._expire, key, f, member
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

    async def _granted(self, member: Member, key: Key) -> bool:
        try:
            return await self._grant(member, key)
        except ValueError as e:
            log.warning('ai: floor %d/%d: bot %d agent %d: %s', *key, *member, e)
        except Exception:
            # The keeper goes on to the other members.
            log.exception('ai: floor %d/%d: bot %d agent %d', *key, *member)
        return False

    def _expire(self, key: Key, f: _Floor, member: Member):
        log.warning('ai: floor %d/%d: lease of bot %d agent %d ended', *key, *member)
        f.lease = None
        self._free(key, f)


def _earliest[T](owing: Iterable[tuple[T, int]]) -> list[T]:
    '''The members that owe the earliest message, in order.'''
    ordered = sorted(owing)
    first = min(since for _, since in ordered)
    return [m for m, since in ordered if since == first]


# The keeper of the floors: lets the given members of this bot wait for the
# floor of a channel, in place of those that waited before, and returns whether
# it answered.
type Ask = Callable[[Key, Sequence[Owing]], Awaitable[bool]]
# Releases the floor of a channel, and returns whether the keeper answered.
type Release = Callable[[Key], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class Channel:
    '''How a bot reads and serves one of its channels: `key` is the chat and the
    topic of the channel, `ready` gives the members that owe a turn there and
    run no other, with the earliest message that each owes, and `hold` gives a
    member the floor, which its next turn, or its running one after a tool call,
    takes with the messages of the channel, and returns the future that the end
    of that turn resolves.'''

    key: Key
    ready: Callable[[], Sequence[Owing]]
    hold: Callable[[int], Awaitable[None]]


@dataclass(slots=True)
class _Seeking:
    '''The task that seeks the floor of `channel`.'''

    channel: Channel
    task: asyncio.Task[None] = field(init=False)
    # The grant that the task waits for, which gives the end of the turn that
    # holds the floor.
    grant: asyncio.Future[Awaitable[None]] | None = None
    # The members that the task asked the keeper with last, or None once the
    # keeper may have dropped one of them.
    asked: tuple[Owing, ...] | None = None
    # Whether the ask of the task is on its way to the keeper.
    asking: bool = False
    # Resolves once the members that owe a turn differ from `asked` while the
    # task waits for the grant, so that it asks again with them.
    changed: asyncio.Future[None] | None = None

    def poke(self):
        if self.changed is not None and not self.changed.done():
            self.changed.set_result(None)

    def recheck(self):
        if (
            self.changed is not None
            and not self.changed.done()
            and tuple(self.channel.ready()) != self.asked
        ):
            self.changed.set_result(None)


def _reported(task: asyncio.Task[None]):
    if not task.cancelled() and (e := task.exception()) is not None:
        log.error('ai: floor: %r', e, exc_info=e)


class Seekers:
    '''Asks the keeper through `ask` for the floor of each channel whose members
    owe turns, gives it to the member that the keeper grants it to, and releases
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
        # The channels whose floors this bot failed to release, or whose ask it
        # failed to withdraw, which the keeper takes back once the bot asks
        # again, and which a stop withdraws.
        self._unreleased: set[Key] = set()

    def seek(self, channel: Channel):
        '''Seeks the floor for the members of `channel` that owe a turn, or lets
        the task that seeks it already ask again with them.'''
        if self._stopped:
            return
        if (s := self._seeking.get(channel.key)) is not None:
            s.recheck()
            return
        if not channel.ready():
            return
        s = self._seeking[channel.key] = _Seeking(channel)
        # The task waits for grants long after the update that started it.
        s.task = asyncio.create_task(self._seek(s), context=contextvars.Context())
        s.task.add_done_callback(_reported)

    def granted(self, key: Key, member: int) -> bool:
        '''Gives the floor of the channel `key` to `member`, unless it owes no
        turn there, it runs another or no task waits for the floor.'''
        if (s := self._seeking.get(key)) is None or s.grant is None or s.grant.done():
            return False
        # The keeper would take an ask on its way after the answer to this grant
        # and take the floor back.
        if s.asking or all(m != member for m, _ in s.channel.ready()):
            # The keeper dropped `member` from the members that wait.
            s.asked = None
            s.recheck()
            return False
        s.grant.set_result(s.channel.hold(member))
        return True

    async def drain(self):
        '''Seeks no floor from now on, withdraws the asks that wait for a grant,
        and returns once each floor that this bot holds went back.'''
        self._stopped = True
        seeking = [*self._seeking.values()]
        for s in seeking:
            s.poke()
        await asyncio.gather(*(s.task for s in seeking), return_exceptions=True)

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
            *(asyncio.wait_for(self._ask(key, ()), STOP_SECS) for key in keys),
            return_exceptions=True,
        )

    async def _seek(self, s: _Seeking):
        key = s.channel.key
        try:
            while not self._stopped and (members := s.channel.ready()):
                if time.time() < self._down:
                    held = s.channel.hold(self._choose(_earliest(members)))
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
        None once no member waits or the keeper fails to answer.'''
        key = s.channel.key
        loop = asyncio.get_running_loop()
        grant = s.grant = loop.create_future()
        try:
            while not grant.done():
                changed = s.changed = loop.create_future()
                members = s.asked = () if self._stopped else tuple(s.channel.ready())
                s.asking = True
                try:
                    answered = await self._ask(key, members)
                finally:
                    s.asking = False
                if not answered:
                    if not members:
                        self._unreleased.add(key)
                    elif not grant.done():
                        self._down = time.time() + RETRY_SECS
                    break
                self._unreleased.discard(key)
                if not members:
                    break
                await asyncio.wait(
                    {grant, changed}, timeout=RETRY_SECS, return_when=asyncio.FIRST_COMPLETED
                )
            return grant.result() if grant.done() else None
        finally:
            s.grant = s.changed = None
