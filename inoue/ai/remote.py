'''The agents of the bots in `REMOTE_AGENT_BOTS`, whose bots call the methods of
each other through private messages between the bots, so that the agents
exchange texts and reactions, list the agents of each bot and share their pages
and widgets.

The text of each such message is a JSON object, which holds the Unix time `at`
of its sending, and the text of the disabled button under it is the hexadecimal
HMAC-SHA256 of the text under `REMOTE_AGENT_KEY`. A call holds the id `from` of
the calling agent within its bot, the `method`, its `arguments` and an `id`, and
its result holds that id as `result` with the JSON `value` that the method
returned, or with the `error` of a call that failed.
Telegram gives the bot that sent a message, so `from` holds no bot, and the key
shows that the bot itself wrote the message, which its token alone could also
send. A call that is about an earlier call of the other bot, such as a reaction
to a text, replies to the message of that call.'''

import asyncio
import hmac
import json
import re
import secrets

from dataclasses import asdict, dataclass
from time import time
from typing import TYPE_CHECKING

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyParameters
from telegram.constants import ChatType
from telegram.error import BadRequest, Forbidden

from bot import bot, disabled_button
from inoue.env import MAX_TEXT_LENGTH, REMOTE_AGENT_BOTS, REMOTE_AGENT_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from telegram import Message

# The key of the callback data of the buttons under a text of another agent.
AGENT_KEY = 'agent'

_TOLD = re.compile(r'([^@]+)@(\d+):(\d+)')

# How far the `at` of a message may lie from the date that Telegram gives it.
# A reply quotes the message that it answers, so the token of a bot reads the
# signed messages of the other, and sends one again only within this time.
SKEW_SECS = 10
# How long a call waits for its result. A bot drops a message sent longer ago,
# such as one that waited for the bot to start, since its caller stopped
# waiting and may call again.
CALL_SECS = 60
# How much of the error of a call its result holds.
ERROR_CHARS = 1000


type JsonValue = Mapping[str, JsonValue] | Sequence[JsonValue] | str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class Bot:
    id: int
    username: str
    name: str


# The bots of `REMOTE_AGENT_BOTS` by their ids, which `resolve` fills.
bots: dict[int, Bot] = {}


async def resolve():
    for username in REMOTE_AGENT_BOTS:
        chat = await bot.get_chat(f'@{username}')
        bots[chat.id] = Bot(chat.id, chat.username or username, chat.first_name or username)


@dataclass(frozen=True, slots=True)
class Remote:
    '''The agent `agent` of the bot with the id `bot`.'''

    bot: int
    agent: str

    @property
    def id(self) -> str:
        known = bots.get(self.bot)
        return f'{self.agent}@{self.bot if known is None else known.username}'


def remote_of(id: str) -> Remote | None:
    '''The agent with the id `id` of the form `<agent>@<username>`, when
    `REMOTE_AGENT_BOTS` lists the bot.'''
    agent, _, username = id.partition('@')
    username = username.lower()
    return next(
        (Remote(b.id, agent) for b in bots.values() if b.username.lower() == username), None
    )


def sender(m: Message) -> int | None:
    '''The bot of `REMOTE_AGENT_BOTS` that sent `m` in its private chat with this bot.'''
    if m.chat.type == ChatType.PRIVATE and (u := m.from_user) is not None and u.id in bots:
        return u.id
    return None


@dataclass(frozen=True, slots=True)
class Told:
    '''A text of the agent `by`, which is the message `message_id` of the chat
    with its bot, and the name that the agent gave itself.'''

    by: Remote
    message_id: int
    name: str | None

    @property
    def shown(self) -> str | None:
        '''The name of the agent, or of its bot.'''
        return self.name or (None if (b := bots.get(self.by.bot)) is None else b.name)

    def markup(self) -> InlineKeyboardMarkup:
        '''The button that shows `USER_ID` the agent and its name under the text
        as the bot posts it, which `told` reads back.'''
        data = f'{AGENT_KEY}_{self.by.agent}@{self.by.bot}:{self.message_id}'
        return InlineKeyboardMarkup.from_button(
            InlineKeyboardButton(signature(self.by.id, self.name), callback_data=data)
        )


def told(markup: InlineKeyboardMarkup) -> Told | None:
    match markup.inline_keyboard:
        case ((InlineKeyboardButton(text=str(text), callback_data=str(data)),),) if (
            t := _TOLD.fullmatch(data.removeprefix(f'{AGENT_KEY}_'))
        ) is not None:
            return Told(Remote(int(t[2]), t[1]), int(t[3]), signed_name(text))
        case _:
            return None


def signature(id: str, name: str | None) -> str:
    '''The text of the button that signs a message of the agent `id` named
    `name`.'''
    return id if name is None else f'{name} ({id})'


def signed_name(text: str) -> str | None:
    '''The name in `text`, the `signature` of an agent, whose id holds no space.'''
    name, paren, rest = text.rpartition(' (')
    return name if paren and rest.endswith(')') else None


@dataclass(frozen=True, slots=True)
class Peer:
    '''The fields of a task of an agent of another bot beside those of a task of
    a local one, whose `source` is that bot.'''

    agent: str
    # The text of this bot that a reaction is to.
    text: str | None = None
    # The error of a `notify` for the agent, whose text the note of a task
    # without a message holds.
    error: str | None = None

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def load(data: str | None) -> Peer | None:
        return None if data is None else Peer(**json.loads(data))


def _mac(body: str) -> str:
    return hmac.new(REMOTE_AGENT_KEY, body.encode(), 'sha256').hexdigest()


def read(m: Message) -> JsonValue:
    '''The JSON of the message `m` of another bot.'''
    body = m.text or ''
    match m.reply_markup:
        case InlineKeyboardMarkup(inline_keyboard=((InlineKeyboardButton(text=mac),),)) if (
            hmac.compare_digest(mac.encode(), _mac(body).encode())
        ):
            letter: JsonValue = json.loads(body)
        case _:
            raise ValueError('bad signature')
    sent = m.date.timestamp()
    match letter:
        case {'at': int(at)} if abs(sent - at) <= SKEW_SECS:
            if time() - sent > CALL_SECS:
                raise ValueError('stale')
            return letter
        case _:
            raise ValueError('bad time')


@dataclass(frozen=True, slots=True)
class Wake:
    '''The message `message_id` of the chat with the bot of the agent `by`,
    which holds a call of `notify` for a page or a widget of that agent.'''

    by: Remote
    message_id: int


# The results that the calls wait for, by the ids of the calls.
_calls: dict[str, asyncio.Future[JsonValue]] = {}


async def _send(to: int, fields: Mapping[str, object], reply_to: int | None = None):
    text = json.dumps({'at': int(time()), **fields}, ensure_ascii=False)
    if (over := len(text) - MAX_TEXT_LENGTH) > 0:
        raise ValueError(f'The text is {over} characters too long.')
    try:
        await bot.send_message(
            to,
            text,
            reply_markup=InlineKeyboardMarkup.from_button(disabled_button(_mac(text))),
            reply_parameters=None if reply_to is None else ReplyParameters(reply_to),
        )
    except (BadRequest, Forbidden) as e:
        raise ValueError(f'Telegram refused the message to the bot {_name(to)}: {e}') from e


def _name(bot_id: int) -> str:
    return f'@{bots[bot_id].username}'


async def call(
    to: int,
    method: str,
    arguments: Mapping[str, object],
    *,
    by: str,
    reply_to: int | None = None,
) -> JsonValue:
    '''Calls the method `method` of the bot `to` with `arguments` as the agent
    `by` of this bot, in reply to the message `reply_to` of that bot, and
    returns the value of the result.'''
    # Telegram gives the id of the message of the call only once it is sent,
    # when its result may have come.
    id = secrets.token_hex(8)
    result = _calls[id] = asyncio.get_running_loop().create_future()
    fields = {'from': by, 'method': method, 'arguments': arguments, 'id': id}
    try:
        await _send(to, fields, reply_to)
        async with asyncio.timeout(CALL_SECS):
            return await result
    except TimeoutError:
        raise ValueError(
            f'The bot {_name(to)} did not answer within {CALL_SECS} seconds.'
        ) from None
    finally:
        del _calls[id]


async def answer(to: int, id: str, value: JsonValue):
    '''Sends the bot `to` the value of its call `id`.'''
    try:
        await _send(to, {'result': id, 'value': value})
    except ValueError as e:
        await fail(to, id, str(e))


async def fail(to: int, id: str, error: str):
    '''Sends the bot `to` the error of its call `id`.'''
    await _send(to, {'result': id, 'error': error[:ERROR_CHARS]})


def settle(id: str, outcome: JsonValue | ValueError):
    '''Ends the wait of the call `id` with its value or its error.'''
    if (result := _calls.get(id)) is None or result.done():
        return
    if isinstance(outcome, ValueError):
        result.set_exception(outcome)
    else:
        result.set_result(outcome)


def _quoted(m: Message) -> object:
    '''The arguments and the caller of the call of this bot that `m` replies to.'''
    if (
        (r := m.reply_to_message) is None
        or (u := r.from_user) is None
        or u.id != bot.bot.id
        or r.text is None
    ):
        return None
    try:
        return json.loads(r.text)
    except ValueError:
        return None


def sent(m: Message) -> tuple[str, str] | None:
    '''The agent of this bot that sent the text that `m` replies to, which is a
    text that the send tool sent or a `notify` of a page or a widget of that
    agent, and the text.'''
    match _quoted(m):
        case {'from': str(agent), 'method': 'tell' | 'notify', 'arguments': {'text': str(text)}}:
            return agent, text
        case _:
            return None


def woken(m: Message, agent: str) -> int | str | None:
    '''The page or the widget of this bot, as `notify` takes it, whose `notify`
    for `agent` the message `m` replies to.'''
    match _quoted(m):
        case {
            'method': 'notify',
            'arguments': {'agent': str(to), 'widget': int(target)}
            | {'agent': str(to), 'page': str(target)},
        } if to == agent:
            return target
        case _:
            return None
