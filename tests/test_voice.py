import asyncio

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import AudioPayload, VoicePayload, inline_responder
from bot.inline_responder import InlineResponder
from inoue import voice
from inoue.ctx import use_context
from inoue.ffmpeg import EncodedVoice
from inoue.voice import VoiceRequest
from inoue.voice_args import VoiceArgs
from inoue.ytdlp import Output

from .fakes import HOST, FakeResponder, settle

if TYPE_CHECKING:
    from collections.abc import Callable

    from inoue.yt_download import Report

REQUEST = VoiceRequest('https://youtu.be/dQw4w9WgXcQ', VoiceArgs())


@pytest.fixture
def answer(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    answer = AsyncMock(return_value=MagicMock(inline_message_id='inline'))
    monkeypatch.setattr(inline_responder.bot, 'answer_guest_query', answer)
    return answer


@pytest.fixture
def converted(monkeypatch: pytest.MonkeyPatch, answer: AsyncMock) -> list[tuple[bool, int]]:
    '''Whether each conversion sent the downloaded audio, and how many guest answers
    were sent before it ended.'''
    converted: list[tuple[bool, int]] = []

    async def convert(rs: InlineResponder, req: VoiceRequest, *, finish: bool):
        await rs.reply('Processing')
        converted.append((finish, answer.await_count))

    monkeypatch.setattr(voice, '_convert', convert)
    return converted


async def test_a_guest_message_answers_once_the_voice_is_ready(
    answer: AsyncMock, converted: list[tuple[bool, int]]
):
    rs = InlineResponder(MagicMock(name='guest message', guest_query_id='guest'))
    await voice.convert(rs, REQUEST)
    assert converted == [(False, 0)]
    answer.assert_awaited_once()


async def test_a_message_sends_the_audio_before_the_voice(converted: list[tuple[bool, int]]):
    await voice.convert(FakeResponder(), REQUEST)
    assert converted == [(True, 0)]


async def test_the_status_of_a_link_follows_the_download_and_then_the_encoding(
    monkeypatch: pytest.MonkeyPatch,
):
    audio = AudioPayload(b'audio')
    output = MagicMock(spec=Output, path='a.m4a', size=3 << 20, duration=19)
    output.finish = lambda rs, *, audio_only: rs.reply(media=audio)

    async def run(url: str, *, audio_only: bool, report: Report):
        report('Extracting')
        await asyncio.sleep(0.01)
        return output

    async def encode(path: str, report: Callable[[int, str], None], *args: object, **kw: object):
        report(0, 'Pass 1')
        await asyncio.sleep(0.01)
        return EncodedVoice(19, b'voice', 32, 1)

    monkeypatch.setattr(voice, 'run_ytdlp', run)
    monkeypatch.setattr(voice, 'encode_voice', encode)
    rs = FakeResponder()
    with use_context(MagicMock(name='update'), None, HOST):
        await voice.convert(rs, REQUEST)
    await settle()

    texts = [text for text, *_ in rs.handle.edits]
    info = r'Processing: `a\.m4a` \(3145728 bytes, 19 s, quality\)'
    assert rs.output[0] == 'Extracting'
    assert rs.output[1] is audio
    assert isinstance(rs.output[2], VoicePayload)
    assert texts[0] == info + '\nPass 1'
    assert texts[-1] == info + '\nEncoded into 5 bytes at 32 kbps in 1 iters'


@pytest.mark.parametrize(
    ('text', 'replied'),
    [
        ('/voice nc', 'watch https://youtu.be/dQw4w9WgXcQ 1:00-'),
        ('/voice https://youtu.be/dQw4w9WgXcQ nc', 'https://example.com'),
    ],
)
async def test_voice_converts_the_link_of_its_argument_or_else_of_the_replied_message(
    monkeypatch: pytest.MonkeyPatch, text: str, replied: str
):
    convert = AsyncMock()
    monkeypatch.setattr(voice, 'convert', convert)
    rs = FakeResponder(text)
    rs.get_message().reply_to_message = FakeResponder(replied).get_message()
    await voice.handle_voice(rs, rs.get_arg())
    # The words of the replied message are free text, so only the command's own
    # words set the parameters.
    convert.assert_awaited_once_with(rs, VoiceRequest(REQUEST.source, VoiceArgs(speed=1.5)))
