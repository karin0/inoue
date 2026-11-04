from unittest.mock import AsyncMock, MagicMock

import pytest

from bot import inline_responder
from bot.inline_responder import InlineResponder
from inoue import voice
from inoue.voice import VoiceRequest
from inoue.voice_args import VoiceArgs

from .fakes import FakeResponder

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
