from typing import TYPE_CHECKING
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest

from telegram.constants import ChatType

from inoue import handlers, sticker, voice, ytdlp
from inoue.ai import session as ai
from inoue.ctx import use_context
from inoue.db import db
from inoue.env import USER_ID
from inoue.gather import Gathering
from inoue.handlers import SKIP_MARK, handle_msg
from inoue.request import classify_link
from inoue.sticker import StickerRequest
from inoue.voice import VoiceRequest
from inoue.voice_args import VoiceArgs, parse_voice_args
from inoue.ytdlp import VideoRequest

from .fakes import HOST, VISITOR, FakeResponder, blank

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

URL = 'https://youtu.be/dQw4w9WgXcQ'


@pytest.fixture(autouse=True)
def _host():
    update = MagicMock(name='update')
    update.effective_chat.type = ChatType.PRIVATE
    update.effective_chat.id = USER_ID
    update.edited_message = None
    with use_context(update, None, HOST):
        yield


@pytest.fixture(autouse=True)
def _answers() -> Generator[None]:
    yield
    with db.conn:
        db.conn.execute('DELETE FROM AiAnswer;')


@pytest.fixture
def convert(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    convert = AsyncMock()
    monkeypatch.setattr(voice, '_convert', convert)
    return convert


@pytest.fixture
def make_sticker(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    make_sticker = AsyncMock()
    monkeypatch.setattr(sticker, '_make_sticker', make_sticker)
    return make_sticker


@pytest.fixture
def run_ytdlp(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    run_ytdlp = AsyncMock()
    monkeypatch.setattr(ytdlp, 'run_ytdlp', run_ytdlp)
    return run_ytdlp


def _private(text: str) -> FakeResponder:
    rs = FakeResponder(text)
    msg = rs.get_message()
    msg.chat.type = ChatType.PRIVATE
    msg.via_bot = None
    msg.forward_origin = None
    return rs


def _voice() -> MagicMock:
    replied = MagicMock(name='voice message')
    blank(replied)
    replied.voice = MagicMock(name='voice', duration=3)
    return replied


def _photo() -> MagicMock:
    replied = MagicMock(name='photo message')
    blank(replied)
    replied.photo = (MagicMock(name='photo', width=512, height=512),)
    return replied


def reply_to(text: str, replied: MagicMock) -> FakeResponder:
    rs = _private(text)
    rs.get_message().reply_to_message = replied
    return rs


def voice_with_caption(caption: str) -> FakeResponder:
    rs = _private(caption)
    rs.get_message().voice = MagicMock(name='voice', duration=3)
    return rs


def request_of(executor: AsyncMock):
    executor.assert_called_once()
    return executor.call_args.args[1]


async def test_reply_to_voice_converts_it_with_the_parameters(convert: AsyncMock):
    replied = _voice()
    await handle_msg(reply_to('nc 10-', replied))
    assert request_of(convert) == VoiceRequest(
        (replied.voice, 3), VoiceArgs(speed=1.5, start_time=10)
    )


async def test_reply_to_voice_that_chats_leaves_it_alone(convert: AsyncMock):
    rs = reply_to('sounds nice', _voice())
    await handle_msg(rs)
    convert.assert_not_called()
    assert rs.replies == []


async def test_caption_that_chats_converts_with_defaults(convert: AsyncMock):
    await handle_msg(voice_with_caption('sounds nice'))
    assert request_of(convert).args == VoiceArgs()


async def test_command_with_bad_parameters_replies_usage(convert: AsyncMock):
    rs = reply_to('/voice sounds nice', _voice())
    await handle_msg(rs)
    convert.assert_not_called()
    assert 'Send or reply' in (rs.replies[0][0] or '')


@pytest.mark.parametrize(
    'rs', [reply_to(f'{SKIP_MARK} nc', _voice()), voice_with_caption(f'sounds nice {SKIP_MARK}')]
)
async def test_skip_mark_leaves_the_message_alone(convert: AsyncMock, rs: FakeResponder):
    await handle_msg(rs)
    convert.assert_not_called()
    assert rs.replies == []


@pytest.mark.parametrize(
    ('text', 'rembg', 'fill'),
    [
        ('', False, False),
        ('rembg', True, False),
        ('512', False, True),
        ('512 rembg', True, True),
        ('what is this', False, False),
    ],
)
async def test_photo_converts_whatever_its_caption_says(
    make_sticker: AsyncMock, text: str, rembg: bool, fill: bool
):
    rs = _private(text)
    photo = rs.get_message().photo = (MagicMock(name='photo', width=512, height=512),)
    await handle_msg(rs)
    assert request_of(make_sticker) == StickerRequest(photo[0], rembg, fill)


async def test_animation_converts_into_a_sticker(convert: AsyncMock, make_sticker: AsyncMock):
    rs = _private('')
    msg = rs.get_message()
    msg.animation = MagicMock(name='animation')
    msg.document = MagicMock(name='document', mime_type='video/mp4')
    await handle_msg(rs)
    convert.assert_not_called()
    assert request_of(make_sticker) == StickerRequest(msg.animation, rembg=False, fill=False)


@pytest.mark.parametrize(
    ('text', 'rembg', 'fill'),
    [('', False, False), ('rembg', True, False), ('rembg 512', True, True)],
)
async def test_reply_to_photo_converts_it_without_other_words(
    make_sticker: AsyncMock, text: str, rembg: bool, fill: bool
):
    replied = _photo()
    await handle_msg(reply_to(text, replied))
    assert request_of(make_sticker) == StickerRequest(replied.photo[0], rembg, fill)


async def test_reply_to_photo_that_chats_leaves_it_alone(
    monkeypatch: pytest.MonkeyPatch, make_sticker: AsyncMock
):
    search = AsyncMock()
    monkeypatch.setattr(handlers, 'search', search)
    rs = reply_to('what is this', _photo())
    await handle_msg(rs)
    make_sticker.assert_not_called()
    search.assert_not_called()
    assert rs.replies == []


@pytest.mark.parametrize(
    ('text', 'url'),
    [
        ('BV1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        (' dQw4w9WgXcQ ', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'),
        (URL, URL),
        ('av80433022 q', 'https://www.bilibili.com/video/av80433022'),
    ],
)
async def test_video_alone_or_with_q_downloads_it(run_ytdlp: AsyncMock, text: str, url: str):
    await handle_msg(_private(text))
    run_ytdlp.assert_called_once_with(url, audio_only=False, report=ANY)


@pytest.mark.parametrize('text', ['BV1GJ411x7h7 nice', f'see {URL}', 'information'])
async def test_video_with_other_words_is_searched(
    monkeypatch: pytest.MonkeyPatch, run_ytdlp: AsyncMock, text: str
):
    search = AsyncMock()
    monkeypatch.setattr(handlers, 'search', search)
    await handle_msg(_private(text))
    run_ytdlp.assert_not_called()
    search.assert_called_once()


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        (
            'BV1GJ411x7h7 nc',
            VoiceRequest('https://www.bilibili.com/video/BV1GJ411x7h7', VoiceArgs(1.5)),
        ),
        (f'{URL} 10- q', VoiceRequest(URL, VoiceArgs(start_time=10, flags='q'))),
        (f'{URL} voice', VoiceRequest(URL, VoiceArgs())),
        ('voice://youtu.be/dQw4w9WgXcQ', VoiceRequest(URL, VoiceArgs())),
    ],
)
async def test_video_with_voice_or_parameters_converts_it(
    convert: AsyncMock, text: str, expected: VoiceRequest
):
    await handle_msg(_private(text))
    assert request_of(convert) == expected


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    claude = AsyncMock()
    monkeypatch.setattr(handlers, 'handle_ai', claude)
    monkeypatch.setattr(handlers, 'AI_CWD', '/ai')
    return claude


def host_guest(text: str, replied: MagicMock | None = None) -> FakeResponder:
    rs = _private(text)
    msg = rs.get_message()
    msg.guest_query_id = 'guest'
    if replied is not None:
        replied.chat_id, replied.message_id = 42, 8
    msg.reply_to_message = replied
    return rs


@pytest.mark.parametrize('text', ['what is this', f'see {URL}', 'information'])
async def test_host_text_in_a_guest_chat_goes_to_claude(claude: AsyncMock, text: str):
    rs = host_guest(text, _photo())
    await handle_msg(rs, direct=False)
    claude.assert_awaited_once_with(rs, rs.get_message(), text)


async def test_host_caption_in_a_guest_chat_goes_to_claude(convert: AsyncMock, claude: AsyncMock):
    rs = voice_with_caption('what is said')
    rs.get_message().guest_query_id = 'guest'
    await handle_msg(rs, direct=False)
    claude.assert_awaited_once()
    convert.assert_not_called()


@pytest.mark.parametrize(
    ('text', 'url'),
    [(URL, URL), ('av80433022 q', 'https://www.bilibili.com/video/av80433022')],
)
async def test_host_video_in_a_guest_chat_downloads_it(
    run_ytdlp: AsyncMock, claude: AsyncMock, text: str, url: str
):
    await handle_msg(host_guest(text), direct=False)
    claude.assert_not_called()
    run_ytdlp.assert_called_once_with(url, audio_only=False, report=ANY)


async def test_host_text_without_a_request_in_a_guest_chat_is_only_logged(
    caplog: pytest.LogCaptureFixture,
):
    rs = host_guest('what is this')
    update = MagicMock(name='update')
    update.effective_chat.type = ChatType.PRIVATE
    update.effective_chat.id = 42
    with use_context(update, None, HOST):
        await handle_msg(rs, direct=False)
    assert rs.replies == []
    assert [r.levelname for r in caplog.records] == ['INFO']


@pytest.mark.parametrize(('text', 'claude_called'), [('nc 10-', False), ('what is said', True)])
async def test_host_reply_to_voice_in_a_guest_chat_converts_only_parameters(
    convert: AsyncMock, claude: AsyncMock, text: str, claude_called: bool
):
    await handle_msg(host_guest(text, _voice()), direct=False)
    assert claude.await_count == claude_called
    assert convert.call_count == (not claude_called)


async def test_host_rembg_in_a_guest_chat_converts_the_sticker(
    make_sticker: AsyncMock, claude: AsyncMock
):
    await handle_msg(host_guest('rembg', _photo()), direct=False)
    claude.assert_not_called()
    assert request_of(make_sticker).rembg


def reply_to_answer(text: str, *, caption: bool = False) -> FakeResponder:
    answer = MagicMock(name='answer', text=None, caption=None)
    blank(answer)
    if caption:
        answer.photo = [MagicMock(name='photo')]
        answer.caption = 'an answer'
    else:
        answer.text = 'an answer'
    answer.from_user.id = handlers.bot.bot.id
    answer.chat_id = 42
    rs = host_guest(text, answer)
    db.add_ai_answer(42, answer.message_id, 'msg')
    return rs


@pytest.mark.parametrize('media', ['voice', 'sticker'])
@pytest.mark.parametrize('caption', [False, True])
@pytest.mark.parametrize('text', ['', 'rembg', 'nc 10-', URL])
async def test_host_reply_to_an_answer_with_media_goes_to_claude(
    claude: AsyncMock, text: str, caption: bool, media: str
):
    rs = reply_to_answer(text, caption=caption)
    setattr(rs.get_message(), media, MagicMock(name=media, duration=3))
    await handle_msg(rs, direct=False)
    claude.assert_awaited_once_with(rs, rs.get_message(), text)


async def test_host_sticker_in_reply_to_a_converted_sticker_converts_it(
    make_sticker: AsyncMock, claude: AsyncMock
):
    converted = MagicMock(name='converted', text=None, caption='😴')
    blank(converted)
    converted.document = MagicMock(name='document', mime_type='image/gif')
    converted.from_user.id = handlers.bot.bot.id
    converted.chat_id = 42
    rs = host_guest('', converted)
    rs.get_message().sticker = MagicMock(name='sticker')
    await handle_msg(rs, direct=False)
    claude.assert_not_called()
    make_sticker.assert_called_once()


async def test_host_bare_reply_to_an_answer_skips_claude(convert: AsyncMock, claude: AsyncMock):
    await handle_msg(reply_to_answer(''), direct=False)
    claude.assert_not_called()


async def test_host_video_with_parameters_in_a_guest_chat_converts_it(
    convert: AsyncMock, claude: AsyncMock
):
    await handle_msg(host_guest(f'{URL} nc'), direct=False)
    claude.assert_not_called()
    assert request_of(convert) == VoiceRequest(URL, VoiceArgs(speed=1.5))


@pytest.mark.parametrize(
    ('query', 'link'),
    [
        (URL, (URL, None, False)),
        (f'{URL} q', (URL, None, True)),
        (f'{URL} nc q', (URL, VoiceArgs(speed=1.5, flags='q'), True)),
        ('voice://youtu.be/dQw4w9WgXcQ', (URL, VoiceArgs(), False)),
    ],
)
async def test_inline_query_reads_the_link(
    monkeypatch: pytest.MonkeyPatch, query: str, link: tuple
):
    answer = AsyncMock()
    monkeypatch.setattr(handlers, 'handle_yt_inline_query', answer)
    await handlers.handle_inline_query(MagicMock(query=query))
    assert answer.call_args.args[1:] == link


async def test_inline_query_with_other_words_renders(monkeypatch: pytest.MonkeyPatch):
    answer, render = MagicMock(), AsyncMock()
    monkeypatch.setattr(handlers, 'handle_yt_inline_query', answer)
    monkeypatch.setattr(handlers, 'handle_render_inline_query', render)
    await handlers.handle_inline_query(MagicMock(query=f'{URL} nice'))
    answer.assert_not_called()
    render.assert_awaited_once()


async def test_inline_voice_request_offers_the_voice_alone():
    query = MagicMock(answer=AsyncMock())
    await ytdlp.handle_yt_inline_query(query, URL, VoiceArgs(speed=1.5), quiet=False)
    (results,) = query.answer.call_args.args
    assert [r.id for r in results] == ['yt_voice']


@pytest.mark.parametrize(
    'args',
    [
        VoiceArgs(),
        VoiceArgs(speed=1.25, flags='dq'),
        VoiceArgs(start_time=90.5, end_time=None, bitrate_k=24, flags='Qs'),
        VoiceArgs(start_time=None, end_time=45, bitrate_k=64),
    ],
)
def test_voice_args_read_back_from_their_words(args: VoiceArgs):
    assert parse_voice_args(str(args)) == args


@pytest.fixture
def ai_mode() -> Generator[None]:
    '''Turns on AI mode in the chat of `FakeResponder` outside any topic.'''
    db.toggle_ai_chat(0, 0)
    yield
    with db.conn:
        db.conn.execute('DELETE FROM AiChat;')


@pytest.fixture
def rg(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    rg = AsyncMock()
    monkeypatch.setattr(handlers, 'search', rg)
    return rg


@pytest.mark.usefixtures('ai_mode')
async def test_host_text_in_ai_mode_goes_to_claude(claude: AsyncMock, rg: AsyncMock):
    rs = _private('what is this')
    await handle_msg(rs)
    claude.assert_awaited_once_with(rs, rs.get_message(), 'what is this')
    rg.assert_not_called()


@pytest.mark.usefixtures('ai_mode')
async def test_skip_mark_in_ai_mode_goes_to_claude(claude: AsyncMock):
    rs = _private(f'what is {SKIP_MARK}')
    await handle_msg(rs)
    claude.assert_awaited_once_with(rs, rs.get_message(), f'what is {SKIP_MARK}')


@pytest.mark.usefixtures('ai_mode')
@pytest.mark.parametrize('rs', [_private(URL), voice_with_caption('nc 10-')])
async def test_host_text_in_ai_mode_asks_for_no_conversion(
    run_ytdlp: AsyncMock, convert: AsyncMock, claude: AsyncMock, rs: FakeResponder
):
    await handle_msg(rs)
    run_ytdlp.assert_not_called()
    convert.assert_not_called()
    claude.assert_awaited_once()


@pytest.mark.usefixtures('ai_mode')
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('voice', MagicMock(name='voice', duration=3)),
        ('photo', (MagicMock(name='photo', width=512, height=512),)),
        ('location', MagicMock(name='location')),
    ],
)
async def test_host_content_without_text_in_ai_mode_goes_to_claude(
    convert: AsyncMock, make_sticker: AsyncMock, claude: AsyncMock, field: str, value: object
):
    rs = _private('')
    setattr(msg := rs.get_message(), field, value)
    await handle_msg(rs)
    convert.assert_not_called()
    make_sticker.assert_not_called()
    claude.assert_awaited_once_with(rs, msg, '')


@pytest.mark.usefixtures('ai_mode')
async def test_host_service_message_in_ai_mode_stays_out_of_claude(claude: AsyncMock):
    rs = _private('')
    rs.get_message().pinned_message = MagicMock(name='pinned')
    await handle_msg(rs)
    claude.assert_not_called()
    assert rs.replies == []


class _Joined(Gathering):
    def __contains__(self, key: object) -> bool:
        return True


@pytest.mark.usefixtures('ai_mode')
@pytest.mark.parametrize('joined', [False, True])
async def test_a_group_message_joins_claude_without_a_mention_only_with_its_album(
    monkeypatch: pytest.MonkeyPatch, claude: AsyncMock, joined: bool
):
    monkeypatch.setattr(ai, '_albums', _Joined() if joined else Gathering())
    rs = _private('')
    msg = rs.get_message()
    msg.chat.type = ChatType.SUPERGROUP
    msg.media_group_id = 'album'
    msg.photo = (MagicMock(name='photo', width=512, height=512),)
    await handle_msg(rs)
    assert claude.called == joined


@pytest.mark.usefixtures('ai_mode')
async def test_host_media_in_reply_to_an_answer_in_ai_mode_goes_to_claude(claude: AsyncMock):
    rs = reply_to_answer('')
    msg = rs.get_message()
    msg.guest_query_id = None
    msg.voice = MagicMock(name='voice', duration=3)
    await handle_msg(rs)
    claude.assert_awaited_once_with(rs, msg, '')


@pytest.mark.usefixtures('ai_mode')
async def test_host_command_in_ai_mode_converts(convert: AsyncMock, claude: AsyncMock):
    await handle_msg(voice_with_caption('/voice nc'))
    claude.assert_not_called()
    assert request_of(convert).args == VoiceArgs(speed=1.5)


@pytest.mark.usefixtures('ai_mode')
async def test_host_text_in_another_topic_stays_out_of_ai_mode(claude: AsyncMock, rg: AsyncMock):
    rs = _private('what is this')
    msg = rs.get_message()
    msg.is_topic_message = True
    msg.message_thread_id = 10
    await handle_msg(rs)
    claude.assert_not_called()
    rg.assert_called_once()


@pytest.mark.usefixtures('ai_mode')
async def test_visitor_text_in_ai_mode_stays_out_of_claude(claude: AsyncMock):
    update = MagicMock(name='update')
    update.edited_message = None
    with use_context(update, None, VISITOR):
        await handle_msg(_private('what is this'))
    claude.assert_not_called()


@pytest.fixture
def visitor_claude(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    '''`handle_visitor`, which takes every message that it gets.'''
    claude = AsyncMock(return_value=True)
    monkeypatch.setattr(handlers, 'handle_visitor', claude)
    monkeypatch.setattr(handlers, 'AI_CWD', '/ai')
    return claude


def as_visitor(edited: bool = False):
    update = MagicMock(name='update')
    update.edited_message = MagicMock(name='edited') if edited else None
    return use_context(update, None, VISITOR)


# Only a text that asks for no conversion goes to Claude without a reply to an
# answer.
@pytest.mark.parametrize(
    ('replied', 'text', 'asks'),
    [
        (_voice, 'why?', True),
        (_voice, 'nc 10-', False),
        (_voice, URL, False),
        (lambda: None, 'nc 10-', True),
        (lambda: None, URL, False),
    ],
)
async def test_visitor_message_in_a_guest_chat_goes_to_claude_before_any_conversion(
    convert: AsyncMock,
    run_ytdlp: AsyncMock,
    visitor_claude: AsyncMock,
    text: str,
    asks: bool,
    replied: Callable[[], MagicMock | None],
):
    rs = host_guest(text, replied())
    with as_visitor():
        await handle_msg(rs, direct=False)
    visitor_claude.assert_awaited_once_with(rs, rs.get_message(), text, asks=asks)
    convert.assert_not_called()
    run_ytdlp.assert_not_called()


async def test_visitor_message_that_claude_leaves_converts_as_before(
    convert: AsyncMock, visitor_claude: AsyncMock
):
    visitor_claude.return_value = False
    with as_visitor():
        await handle_msg(host_guest('nc 10-', _voice()), direct=False)
    visitor_claude.assert_awaited_once()
    convert.assert_called_once()


async def test_visitor_edit_or_bare_reply_skips_claude(
    convert: AsyncMock, visitor_claude: AsyncMock
):
    with as_visitor(edited=True):
        await handle_msg(host_guest('why?', _voice()), direct=False)
    with as_visitor():
        await handle_msg(host_guest('', _voice()), direct=False)
    visitor_claude.assert_not_called()


@pytest.mark.usefixtures('ai_mode')
async def test_host_edit_in_ai_mode_starts_no_turn(claude: AsyncMock, rg: AsyncMock):
    update = MagicMock(name='update')
    update.effective_chat.type = ChatType.PRIVATE
    update.effective_chat.id = USER_ID
    with use_context(update, None, HOST):
        await handle_msg(_private('what is this'))
    claude.assert_not_called()
    rg.assert_not_called()


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        (URL, VideoRequest(URL)),
        (f'{URL} q', VideoRequest(URL)),
        (f'{URL} s', VideoRequest(URL, silent=True)),
        (f'{URL} s q', VideoRequest(URL, silent=True)),
        (f'{URL} voice s', VoiceRequest(URL, VoiceArgs(flags='s'))),
        (f'{URL} 64ks', VoiceRequest(URL, VoiceArgs(bitrate_k=64, flags='s'))),
    ],
)
def test_the_silent_word_alone_after_a_link_asks_for_its_video(text: str, expected: object):
    assert classify_link(text) == expected


async def test_a_silent_link_downloads_without_a_status(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(handlers, 'download', download := AsyncMock())
    await handle_msg(rs := _private(f'{URL} s'))
    download.assert_awaited_once_with(rs, URL, quiet=True)


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    '''Makes every chat the channel `#1`, and returns the handler of its
    messages.'''
    monkeypatch.setattr(handlers, 'channel_of', lambda _: 1)
    monkeypatch.setattr(handlers, 'handle_channel', heard := AsyncMock())
    return heard


@pytest.mark.usefixtures('ai_mode')
async def test_host_text_in_a_channel_goes_to_its_agents(claude: AsyncMock, channel: AsyncMock):
    rs = _private('what is this')
    await handle_msg(rs)
    channel.assert_awaited_once_with(rs, rs.get_message(), 'what is this', 1)
    claude.assert_not_called()


@pytest.mark.usefixtures('ai_mode')
async def test_no_agent_takes_a_service_message_an_edit_or_another_bots_command_in_a_channel(
    claude: AsyncMock, channel: AsyncMock
):
    rs = _private('')
    rs.get_message().pinned_message = MagicMock(name='pinned')
    await handle_msg(rs)
    # The command of another bot goes to its agents alone.
    await handle_msg(_private('/join@other_bot claw'))
    with use_context(MagicMock(name='update'), None, HOST):
        await handle_msg(_private('what is this'))
    channel.assert_not_called()
    claude.assert_not_called()
