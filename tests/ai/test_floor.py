import asyncio

from typing import TYPE_CHECKING

import pytest

from inoue.ai import floor

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

KEY = (-1005, 8)


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(floor, 'GATHER_SECS', 0)


def owing(*members: int, since: int = 20) -> list[floor.Owing]:
    '''The `members`, which owe the message `since` first.'''
    return [(m, since) for m in members]


def held(run: Callable[[int], Awaitable[None]]) -> Callable[[int], Awaitable[None]]:
    '''The `hold` of a channel whose member runs `run` at once.'''
    return lambda member: asyncio.ensure_future(run(member))


class Bots:
    '''Bots whose seekers reach one keeper in this process, where each member
    of a bot owes the turns of `owed` and each turn records when it runs.'''

    def __init__(self, *, lease_secs: float = 60):
        self.keeper = floor.Keeper(self._grant, lease_secs, min)
        self.seekers: dict[int, floor.Seekers] = {}
        self.owed: dict[int, dict[int, int]] = {}
        self.busy: dict[int, set[int]] = {}
        self.log: list[tuple[str, int, int]] = []
        self.declines: set[int] = set()
        self.releases: list[int] = []

    def add(self, bot: int, owed: dict[int, int]) -> floor.Channel:
        async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
            self.keeper.ask(bot, key, members)
            return True

        async def release(key: floor.Key) -> bool:
            self.releases.append(bot)
            self.keeper.release(bot, key)
            return True

        self.seekers[bot] = floor.Seekers(ask, release, min)
        self.owed[bot] = owed
        self.busy[bot] = set()
        return self.channel(bot)

    def channel(self, bot: int) -> floor.Channel:
        async def run(member: int):
            self.log.append(('start', bot, member))
            await asyncio.sleep(0.01)
            self.owed[bot][member] -= 1
            self.log.append(('end', bot, member))

        def ready() -> list[floor.Owing]:
            return owing(*(m for m, n in self.owed[bot].items() if n and m not in self.busy[bot]))

        return floor.Channel(KEY, ready, held(run))

    async def _grant(self, member: floor.Member, key: floor.Key) -> bool:
        bot, agent = member
        if bot in self.declines:
            raise ValueError('offline')
        return self.seekers[bot].granted(key, agent)

    async def settle(self):
        # A seeker that misses a grant waits for `RETRY_SECS`.
        async with asyncio.timeout(1):
            while tasks := [t.task for s in self.seekers.values() for t in s._seeking.values()]:
                await asyncio.gather(*tasks)


def overlaps(log: list[tuple[str, int, int]]) -> bool:
    running = 0
    for event, *_ in log:
        running += 1 if event == 'start' else -1
        if running > 1:
            return True
    return False


async def test_the_members_of_every_bot_take_the_floor_one_at_a_time():
    bots = Bots()
    one, two = bots.add(1, {3: 1, 5: 1}), bots.add(2, {4: 2})
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await bots.settle()
    starts = [(bot, m) for event, bot, m in bots.log if event == 'start']
    assert sorted(starts) == [(1, 3), (1, 5), (2, 4), (2, 4)]
    assert not overlaps(bots.log)
    # The keeper chooses among the members, whichever bot runs them.
    assert starts[:2] == [(1, 3), (1, 5)]


async def test_the_keeper_chooses_among_the_members_of_every_bot_alike():
    choices: list[list[floor.Member]] = []

    def choose(members: Sequence[floor.Member]) -> floor.Member:
        choices.append([*members])
        return members[-1]

    async def grant(_: floor.Member, __: floor.Key) -> bool:
        return True

    keeper = floor.Keeper(grant, 60, choose)
    keeper.ask(1, KEY, owing(3, 5))
    keeper.ask(2, KEY, owing(4))
    await asyncio.sleep(0.01)
    assert choices == [[(1, 3), (1, 5), (2, 4)]]
    assert keeper._floors[KEY].holder == (2, 4)
    keeper.stop()


async def test_a_member_that_ends_a_turn_waits_after_the_others():
    bots = Bots()
    one, two = bots.add(1, {3: 2}), bots.add(2, {4: 1})
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await bots.settle()
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(1, 3), (2, 4), (1, 3)]


async def test_a_member_that_owes_a_later_message_waits_for_those_that_owe_an_earlier_one():
    granted: list[floor.Member] = []

    async def grant(member: floor.Member, _: floor.Key) -> bool:
        granted.append(member)
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3, 4, 5))
    await asyncio.sleep(0.01)
    keeper.release(1, KEY)
    await asyncio.sleep(0.01)
    # The answer of 4 makes 3 owe it while 5 still owes the first message.
    keeper.release(1, KEY)
    keeper.ask(1, KEY, [(3, 21), (5, 20)])
    await asyncio.sleep(0.01)
    keeper.release(1, KEY)
    await asyncio.sleep(0.01)
    assert granted == [(1, 3), (1, 4), (1, 5), (1, 3)]
    keeper.stop()


async def test_the_keeper_chooses_among_the_members_that_owe_the_earliest_message():
    choices: list[list[floor.Member]] = []

    def choose(members: Sequence[floor.Member]) -> floor.Member:
        choices.append([*members])
        return members[0]

    async def grant(_: floor.Member, __: floor.Key) -> bool:
        return True

    keeper = floor.Keeper(grant, 60, choose)
    keeper.ask(1, KEY, owing(3, 4, 5))
    for _ in range(3):
        await asyncio.sleep(0.01)
        keeper.release(1, KEY)
    keeper.ask(1, KEY, owing(3, 4, 5, since=22))
    await asyncio.sleep(0.01)
    # The member that held the floor last goes after the others.
    assert choices[-1] == [(1, 3), (1, 4)]
    keeper.stop()


async def test_a_member_keeps_its_place_while_its_bot_leaves_it_out():
    granted: list[floor.Member] = []

    async def grant(member: floor.Member, _: floor.Key) -> bool:
        granted.append(member)
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3))
    keeper.ask(2, KEY, owing(4, 5))
    await asyncio.sleep(0.01)
    # 5 runs another turn for a while.
    keeper.ask(2, KEY, owing(4))
    keeper.release(1, KEY)
    await asyncio.sleep(0.01)
    keeper.ask(1, KEY, owing(3, since=21))
    keeper.release(2, KEY)
    keeper.ask(2, KEY, owing(5))
    await asyncio.sleep(0.01)
    keeper.release(2, KEY)
    await asyncio.sleep(0.01)
    assert granted == [(1, 3), (2, 4), (2, 5), (1, 3)]
    keeper.stop()


async def test_a_bot_releases_the_floor_after_each_turn_before_it_asks_again():
    bots = Bots()
    one, two = bots.add(1, {3: 1, 5: 1}), bots.add(2, {4: 1})
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await bots.settle()
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(1, 3), (1, 5), (2, 4)]
    assert not overlaps(bots.log)
    assert bots.releases == [1, 1, 2]


async def test_a_bot_asks_again_with_its_members_once_they_change_while_it_waits():
    bots = Bots()
    hung = asyncio.Event()

    async def hang(member: int):
        await hung.wait()
        bots.owed[2][member] -= 1

    bots.add(2, {4: 1})
    bots.seekers[2].seek(floor.Channel(KEY, bots.channel(2).ready, held(hang)))
    await asyncio.sleep(0.01)
    one = bots.add(1, {3: 1})
    bots.seekers[1].seek(one)
    await asyncio.sleep(0.01)
    # A message for member 5 comes while member 4 holds the floor.
    bots.owed[1][5] = 1
    bots.seekers[1].seek(one)
    await asyncio.sleep(0.01)
    assert bots.keeper._floors[KEY].waiting.keys() == {(1, 3), (1, 5)}
    hung.set()
    await bots.settle()


async def test_a_bot_declines_a_member_that_turned_busy_and_the_keeper_grants_another():
    bots = Bots()
    channel = bots.add(1, {3: 1, 5: 1})
    hung = asyncio.Event()

    async def hang(member: int):
        await hung.wait()
        bots.owed[2][member] -= 1

    bots.add(2, {4: 1})
    bots.seekers[2].seek(floor.Channel(KEY, bots.channel(2).ready, held(hang)))
    await asyncio.sleep(0.01)
    bots.seekers[1].seek(channel)
    await asyncio.sleep(0.01)
    # Member 3 starts a turn of its own while its bot waits for the floor.
    bots.busy[1].add(3)
    hung.set()
    await asyncio.sleep(0.05)
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(1, 5)]
    bots.busy[1].clear()
    bots.seekers[1].seek(channel)
    await bots.settle()
    assert ('start', 1, 3) in bots.log


async def test_a_member_that_runs_another_turn_waits_until_it_ends():
    bots = Bots()
    channel = bots.add(1, {3: 1, 5: 1})
    bots.busy[1].add(3)
    bots.seekers[1].seek(channel)
    await bots.settle()
    assert [m for event, _, m in bots.log if event == 'start'] == [5]
    bots.busy[1].clear()
    bots.seekers[1].seek(channel)
    await bots.settle()
    assert [m for event, _, m in bots.log if event == 'start'] == [5, 3]


async def test_the_keeper_passes_over_a_bot_that_fails_to_take_the_floor():
    bots = Bots()
    one, two = bots.add(1, {3: 1}), bots.add(2, {4: 1})
    bots.declines.add(1)
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await asyncio.sleep(0.05)
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(2, 4)]
    await bots.seekers[1].stop()
    await bots.settle()


async def test_a_lease_that_ends_frees_the_floor(caplog: pytest.LogCaptureFixture):
    bots = Bots(lease_secs=0.01)
    hung = asyncio.Event()

    async def hang(_: int):
        await hung.wait()

    bots.add(1, {3: 1})
    bots.seekers[1].seek(floor.Channel(KEY, bots.channel(1).ready, held(hang)))
    two = bots.add(2, {4: 1})
    bots.seekers[2].seek(two)
    await asyncio.sleep(0.1)
    assert ('start', 2, 4) in bots.log
    assert any('lease of bot 1 agent 3 ended' in m for m in caplog.messages)
    hung.set()
    await bots.seekers[1].stop()
    await bots.settle()


async def test_without_the_keeper_the_members_of_a_bot_take_turns_one_after_another():
    asked: list[list[int]] = []
    log: list[tuple[str, int, int]] = []
    owed = {3: 1, 5: 1}

    async def ask(_: floor.Key, members: Sequence[floor.Owing]) -> bool:
        asked.append([m for m, _ in members])
        return False

    async def release(_: floor.Key) -> bool:
        raise AssertionError('released a floor that no keeper granted')

    async def run(member: int):
        log.append(('start', 1, member))
        await asyncio.sleep(0.01)
        owed[member] -= 1
        log.append(('end', 1, member))

    seekers = floor.Seekers(ask, release, min)
    seekers.seek(floor.Channel(KEY, lambda: owing(*(m for m, n in owed.items() if n)), held(run)))
    await asyncio.gather(*(s.task for s in seekers._seeking.values()))
    assert [m for event, _, m in log if event == 'start'] == [3, 5]
    assert not overlaps(log)
    # The bot gives up the keeper for a while after it failed to answer.
    assert asked == [[3, 5]]


async def test_a_grant_that_no_seeker_waits_for_is_refused():
    async def ask(_: floor.Key, __: Sequence[floor.Owing]) -> bool:
        return True

    async def release(_: floor.Key) -> bool:
        return True

    assert not floor.Seekers(ask, release).granted(KEY, 3)


async def test_the_keeper_passes_over_a_bot_whose_grant_breaks(caplog: pytest.LogCaptureFixture):
    bots = Bots()
    one, two = bots.add(1, {3: 1}), bots.add(2, {4: 1})
    grant = bots.keeper._grant

    async def breaks(member: floor.Member, key: floor.Key) -> bool:
        if member[0] == 1:
            raise RuntimeError('boom')
        return await grant(member, key)

    bots.keeper._grant = breaks
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await asyncio.sleep(0.05)
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(2, 4)]
    assert any('boom' in (r.exc_text or '') for r in caplog.records)
    await bots.seekers[1].stop()
    await bots.settle()


async def test_a_bot_that_asks_again_gives_back_the_floor_of_its_member():
    taken: list[floor.Member] = []

    async def grant(member: floor.Member, _: floor.Key) -> bool:
        taken.append(member)
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3))
    await asyncio.sleep(0.01)
    # The bot restarted and lost its release.
    keeper.ask(1, KEY, owing(3))
    keeper.ask(2, KEY, owing(4))
    await asyncio.sleep(0.01)
    assert taken == [(1, 3), (2, 4)]
    keeper.stop()


async def test_a_bot_asks_again_once_a_member_that_turned_busy_is_idle():
    bots = Bots()
    one, two = bots.add(1, {3: 1}), bots.add(2, {4: 1})
    bots.seekers[2].seek(two)
    await asyncio.sleep(0.01)
    # Member 3 starts a turn of its own after its bot asked for the floor.
    bots.seekers[1].seek(one)
    await asyncio.sleep(0)
    bots.busy[1].add(3)
    await asyncio.sleep(0.05)
    assert ('start', 1, 3) not in bots.log
    bots.busy[1].clear()
    bots.seekers[1].seek(one)
    await bots.settle()
    assert ('start', 1, 3) in bots.log


async def test_a_bot_asks_again_only_once_its_members_change():
    asked: list[list[int]] = []
    owed = {3: 1}

    async def ask(_: floor.Key, members: Sequence[floor.Owing]) -> bool:
        asked.append([m for m, _ in members])
        return True

    async def release(_: floor.Key) -> bool:
        return True

    async def run(member: int):
        owed[member] -= 1

    seekers = floor.Seekers(ask, release)
    channel = floor.Channel(KEY, lambda: owing(*(m for m, n in owed.items() if n)), held(run))
    seekers.seek(channel)
    await asyncio.sleep(0.01)
    # A turn of member 3 about another event ends.
    seekers.seek(channel)
    await asyncio.sleep(0.01)
    assert asked == [[3]]
    owed[5] = 1
    seekers.seek(channel)
    await asyncio.sleep(0.01)
    assert asked == [[3], [3, 5]]
    await seekers.stop()


async def test_a_bot_takes_no_grant_while_its_ask_is_on_its_way():
    asked: list[list[int]] = []
    answer = asyncio.Event()
    owed = {3: 1}

    async def ask(_: floor.Key, members: Sequence[floor.Owing]) -> bool:
        asked.append([m for m, _ in members])
        if len(asked) == 1:
            await answer.wait()
        return True

    async def release(_: floor.Key) -> bool:
        return True

    async def run(member: int):
        owed[member] -= 1

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(*(m for m, n in owed.items() if n)), held(run)))
    await asyncio.sleep(0)
    # The keeper may take this ask after the answer to the grant, and would take
    # the floor back.
    assert not seekers.granted(KEY, 3)
    answer.set()
    await asyncio.sleep(0.01)
    # The bot asks again, since the keeper dropped member 3 when it chose it.
    assert asked == [[3], [3]]
    assert seekers.granted(KEY, 3)
    async with asyncio.timeout(1):
        await asyncio.gather(*(s.task for s in seekers._seeking.values()))


async def test_a_drain_withdraws_an_ask_that_waits_for_a_grant():
    asked: list[list[int]] = []

    async def ask(_: floor.Key, members: Sequence[floor.Owing]) -> bool:
        asked.append([m for m, _ in members])
        return True

    async def release(_: floor.Key) -> bool:
        raise AssertionError('released a floor that no keeper granted')

    seekers = floor.Seekers(ask, release)
    channel = floor.Channel(KEY, lambda: owing(3), held(lambda _: asyncio.sleep(0)))
    seekers.seek(channel)
    await asyncio.sleep(0.01)
    async with asyncio.timeout(1):
        await seekers.drain()
    assert asked == [[3], []]
    assert seekers._seeking == {}
    seekers.seek(channel)
    assert seekers._seeking == {}


async def test_a_stop_withdraws_again_an_ask_that_a_drain_failed_to_withdraw():
    asked: list[list[int]] = []

    async def ask(_: floor.Key, members: Sequence[floor.Owing]) -> bool:
        asked.append([m for m, _ in members])
        # The keeper fails to answer the first withdrawal.
        return bool(members) or len(asked) > 2

    async def release(_: floor.Key) -> bool:
        raise AssertionError('released a floor that no keeper granted')

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(3), held(lambda _: asyncio.sleep(0))))
    await asyncio.sleep(0.01)
    async with asyncio.timeout(1):
        await seekers.drain()
        await seekers.stop()
    assert asked == [[3], [], []]


async def test_a_drain_returns_once_the_turn_that_holds_the_floor_gave_it_back():
    released: list[floor.Key] = []
    ended = asyncio.Event()

    async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
        if members:
            asyncio.get_running_loop().call_soon(seekers.granted, key, members[0][0])
        return True

    async def release(key: floor.Key) -> bool:
        released.append(key)
        return True

    async def run(_: int):
        await ended.wait()

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(3), held(run)))
    await asyncio.sleep(0.01)
    drained = asyncio.ensure_future(seekers.drain())
    await asyncio.sleep(0.01)
    assert not drained.done()
    ended.set()
    async with asyncio.timeout(1):
        await drained
    # The member still owes a turn, which waits for the next start.
    assert released == [KEY]
    assert seekers._seeking == {}


async def test_a_bot_whose_members_turned_busy_declines_the_floor_to_the_next_bot():
    bots = Bots(lease_secs=60)
    one, two = bots.add(1, {3: 1}), bots.add(2, {4: 1})
    bots.seekers[1].seek(one)
    bots.seekers[2].seek(two)
    await asyncio.sleep(0)
    # The keeper grants the floor to bot 1 first, whose member started a turn.
    bots.busy[1].add(3)
    await asyncio.sleep(0.05)
    assert [(bot, m) for event, bot, m in bots.log if event == 'start'] == [(2, 4)]
    bots.busy[1].clear()
    bots.seekers[1].seek(one)
    await bots.settle()


async def test_a_seeker_that_breaks_logs_its_error_after_it_gave_the_floor_back(
    caplog: pytest.LogCaptureFixture,
):
    bots = Bots()
    channel = bots.add(1, {3: 1})

    def ready() -> Sequence[floor.Owing]:
        # The task reads the members once more after the turn.
        if bots.log:
            raise OSError('disk')
        return channel.ready()

    bots.seekers[1].seek(floor.Channel(KEY, ready, channel.hold))
    [s] = bots.seekers[1]._seeking.values()
    await asyncio.gather(s.task, return_exceptions=True)
    assert [event for event, *_ in bots.log] == ['start', 'end']
    assert bots.releases == [1]
    assert any('disk' in (r.exc_text or '') for r in caplog.records)


async def test_the_keeper_grants_the_floor_to_another_bot_after_a_release_with_none_waiting():
    granted: list[floor.Member] = []

    async def grant(member: floor.Member, _: floor.Key) -> bool:
        granted.append(member)
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3))
    await asyncio.sleep(0.01)
    keeper.release(1, KEY)
    # Bot 2 asks after bot 1 asks again, within the wait of the grant.
    keeper.ask(1, KEY, owing(3))
    keeper.ask(2, KEY, owing(4))
    await asyncio.sleep(0.01)
    assert granted == [(1, 3), (2, 4)]
    keeper.stop()


async def test_a_release_that_comes_before_the_answer_to_its_grant_frees_the_floor_then():
    started = asyncio.Event()
    taken = asyncio.Event()
    granted: list[floor.Member] = []

    async def grant(member: floor.Member, _: floor.Key) -> bool:
        granted.append(member)
        if len(granted) == 1:
            started.set()
            await taken.wait()
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3))
    await started.wait()
    keeper.ask(2, KEY, owing(4))
    # The turn of the member of bot 1 ended before the answer to its grant came.
    keeper.release(1, KEY)
    taken.set()
    await asyncio.sleep(0.01)
    assert granted == [(1, 3), (2, 4)]
    assert keeper._floors[KEY].holder == (2, 4)
    keeper.stop()


async def test_a_bot_releases_the_floor_that_it_holds_while_another_floor_fails():
    other = (-1005, 9)
    released: list[floor.Key] = []
    granted = asyncio.Event()
    owed = {KEY: {3: 1}, other: {5: 1}}

    async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
        if key == other:
            return False
        if members:
            asyncio.get_running_loop().call_soon(seekers.granted, key, members[0][0])
        return True

    async def release(key: floor.Key) -> bool:
        released.append(key)
        return True

    def channel(key: floor.Key) -> floor.Channel:
        async def run(member: int):
            if key == KEY:
                await granted.wait()
            owed[key][member] -= 1

        return floor.Channel(key, lambda: owing(*(m for m, n in owed[key].items() if n)), held(run))

    seekers = floor.Seekers(ask, release, min)
    seekers.seek(channel(KEY))
    await asyncio.sleep(0.01)
    # The keeper fails to answer for the other channel meanwhile.
    seekers.seek(channel(other))
    await asyncio.sleep(0.01)
    granted.set()
    async with asyncio.timeout(1):
        await asyncio.gather(*(s.task for s in seekers._seeking.values()))
    assert released == [KEY]


async def test_a_stop_withdraws_a_floor_whose_release_failed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(floor, 'RELEASE_RETRY_SECS', 0)
    withdrawn: list[floor.Key] = []
    owed = {3: 1}

    async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
        if members:
            asyncio.get_running_loop().call_soon(seekers.granted, key, members[0][0])
        else:
            withdrawn.append(key)
        return True

    async def release(_: floor.Key) -> bool:
        return False

    async def run(member: int):
        owed[member] -= 1

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(*(m for m, n in owed.items() if n)), held(run)))
    async with asyncio.timeout(1):
        await asyncio.gather(*(s.task for s in seekers._seeking.values()))
    assert seekers._seeking == {}
    await seekers.stop()
    assert withdrawn == [KEY]


async def test_a_stop_tells_the_keeper_that_the_bot_waits_for_and_holds_no_floor():
    other = (-1005, 9)
    released: list[floor.Key] = []
    withdrawn: list[floor.Key] = []
    running = asyncio.Event()

    async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
        if not members:
            withdrawn.append(key)
        elif key == KEY:
            asyncio.get_running_loop().call_soon(seekers.granted, key, members[0][0])
        return True

    async def release(key: floor.Key) -> bool:
        released.append(key)
        return True

    async def run(_: int):
        running.set()
        await asyncio.Event().wait()

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(3), held(run)))
    # The bot waits for the floor of the other channel.
    seekers.seek(floor.Channel(other, lambda: owing(5), held(run)))
    await running.wait()
    await seekers.stop()
    assert released == []
    assert sorted(withdrawn) == [KEY, other]
    # A stopped bot seeks no floor.
    seekers.seek(floor.Channel(KEY, lambda: owing(3), held(run)))
    assert seekers._seeking == {}


async def test_a_bot_releases_again_a_floor_whose_release_failed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(floor, 'RELEASE_RETRY_SECS', 0)
    answers = iter((False, True))
    released: list[floor.Key] = []
    owed = {3: 1}

    async def ask(key: floor.Key, members: Sequence[floor.Owing]) -> bool:
        if members:
            asyncio.get_running_loop().call_soon(seekers.granted, key, members[0][0])
        return True

    async def release(key: floor.Key) -> bool:
        released.append(key)
        return next(answers)

    async def run(member: int):
        owed[member] -= 1

    seekers = floor.Seekers(ask, release)
    seekers.seek(floor.Channel(KEY, lambda: owing(*(m for m, n in owed.items() if n)), held(run)))
    async with asyncio.timeout(1):
        await asyncio.gather(*(s.task for s in seekers._seeking.values()))
    assert released == [KEY, KEY]


async def test_an_ask_of_a_bot_whose_grant_is_on_its_way_keeps_the_floor_its_own():
    started = asyncio.Event()
    taken = asyncio.Event()

    async def grant(_: floor.Member, __: floor.Key) -> bool:
        started.set()
        await taken.wait()
        return True

    keeper = floor.Keeper(grant, 60, min)
    keeper.ask(1, KEY, owing(3))
    await started.wait()
    # The bot asks again before the answer comes.
    keeper.ask(1, KEY, owing(3))
    taken.set()
    await asyncio.sleep(0.01)
    assert keeper._floors[KEY].holder == (1, 3)
    keeper.stop()
