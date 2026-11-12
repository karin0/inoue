'''The agents of the bots in `REMOTE_AGENT_BOTS`, which exchange texts and reactions
with the agents of this bot through private messages between the bots.

Each such message is the hexadecimal HMAC-SHA256 of a JSON object under
`REMOTE_AGENT_KEY`, a space and the object. The object holds the ids `to` and
`from` of two agents, each within its own bot, the Unix time `at` of its
sending, and one of `text`, `reaction` and `undelivered`. Telegram gives the bot
that sent a message, so `from` holds no bot, and the key shows that the bot
itself wrote the message, which its token alone could also send. A reaction and
a refusal reply to the message of the text that they are about.'''

import hmac
import json
import re

from dataclasses import asdict, dataclass
from time import time
from typing import TYPE_CHECKING

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyParameters
from telegram.constants import ChatType
from telegram.error import BadRequest, Forbidden

from bot import bot
from inoue.env import MAX_TEXT_LENGTH, REMOTE_AGENT_BOTS, REMOTE_AGENT_KEY

if TYPE_CHECKING:
    from telegram import Message

# The key of the callback data of the buttons under a text of another agent.
AGENT_KEY = 'agent'

_TOLD = re.compile(r'([^@]+)@(\d+):(\d+)')

# How far the `at` of a message may lie from the date that Telegram gives it.
# A reply quotes the message that it answers, so the token of a bot reads the
# signed messages of the other, and sends one again only within this time.
SKEW_SECS = 10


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
        '''The buttons that show `USER_ID` the agent and its name under the text
        as the bot posts it, which `told` reads back.'''
        data = f'{AGENT_KEY}_{self.by.agent}@{self.by.bot}:{self.message_id}'
        rows = [(InlineKeyboardButton(f'From agent {self.by.id}', callback_data=data),)]
        if self.name is not None:
            rows.append((InlineKeyboardButton(self.name, callback_data=f'{AGENT_KEY}_name'),))
        return InlineKeyboardMarkup(rows)


def told(markup: InlineKeyboardMarkup) -> Told | None:
    match markup.inline_keyboard:
        case ((InlineKeyboardButton(callback_data=str(data)),), *rest) if (
            t := _TOLD.fullmatch(data.removeprefix(f'{AGENT_KEY}_'))
        ) is not None:
            return Told(Remote(int(t[2]), t[1]), int(t[3]), rest[0][0].text if rest else None)
        case _:
            return None


@dataclass(frozen=True, slots=True)
class Peer:
    '''The fields of a task of an agent of another bot beside those of a task of
    a local one, whose `source` is that bot.'''

    agent: str
    # The name that the agent gave itself, and the message of its text in the
    # chat with its bot. The note of a task with neither this message nor a
    # reaction is a text that the bot refused.
    name: str | None = None
    message_id: int | None = None
    # The text of this bot that a reaction is to.
    text: str | None = None

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def load(data: str | None) -> Peer | None:
        return None if data is None else Peer(**json.loads(data))


def _mac(body: str) -> str:
    return hmac.new(REMOTE_AGENT_KEY, body.encode(), 'sha256').hexdigest()


def read(m: Message) -> object:
    '''The JSON of the message `m` of another bot.'''
    mac, _, body = (m.text or '').partition(' ')
    if not hmac.compare_digest(mac.encode(), _mac(body).encode()):
        raise ValueError('bad signature')
    letter = json.loads(body)
    match letter:
        case {'at': int(at)} if abs(m.date.timestamp() - at) <= SKEW_SECS:
            return letter
        case _:
            raise ValueError('bad time')


async def _send(to: Remote, fields: dict[str, object], reply_to: int | None = None):
    body = json.dumps({'to': to.agent, 'at': int(time()), **fields}, ensure_ascii=False)
    text = f'{_mac(body)} {body}'
    if (over := len(text) - MAX_TEXT_LENGTH) > 0:
        raise ValueError(f'The text is {over} characters too long.')
    try:
        await bot.send_message(
            to.bot,
            text,
            reply_parameters=None if reply_to is None else ReplyParameters(reply_to),
        )
    except (BadRequest, Forbidden) as e:
        raise ValueError(f'Telegram refused the message to agent {to.id}: {e}') from e


async def tell(to: Remote, by: str, name: str | None, text: str):
    fields: dict[str, object] = {'from': by, 'text': text}
    if name is not None:
        fields['name'] = name
    await _send(to, fields)


async def react(to: Told, by: str, emoji: str):
    '''Passes the reaction of the agent `by` to the text `to`, or takes it away
    when `emoji` is empty.'''
    await _send(to.by, {'from': by, 'reaction': emoji}, to.message_id)


async def refuse(to: Remote, by: str, message_id: int):
    '''Tells the agent `to` that this bot has no agent `by` for its text
    `message_id`.'''
    await _send(to, {'from': by, 'undelivered': True}, message_id)


def sent(m: Message, by: str) -> str | None:
    '''The text that the agent `by` of this bot sent in the message that `m`
    replies to.'''
    if (
        (r := m.reply_to_message) is None
        or (u := r.from_user) is None
        or u.id != bot.bot.id
        or r.text is None
    ):
        return None
    try:
        match json.loads(r.text.partition(' ')[2]):
            case {'from': str(agent), 'text': str(text)} if agent == by:
                return text
            case _:
                return None
    except ValueError:
        return None
