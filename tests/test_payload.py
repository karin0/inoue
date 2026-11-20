from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram import PhotoSize, Sticker
from telegram.request import RequestData
from telegram.request._requestparameter import RequestParameter

from bot import PhotoPayload, StickerPayload, VideoPayload, VoicePayload, payload


def sticker(*, animated: bool = False, video: bool = False, thumbnail: bool = True) -> Sticker:
    thumb = PhotoSize('thumb', 't', 128, 128) if thumbnail else None
    return Sticker('file', 'f', 512, 512, animated, video, Sticker.REGULAR, thumbnail=thumb)


@pytest.fixture
def download(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setattr(payload, 'download', download := AsyncMock(return_value=b'image'))
    return download


@pytest.mark.parametrize(
    ('s', 'file_id'),
    [
        (sticker(), 'file'),
        (sticker(animated=True), 'thumb'),
        (sticker(video=True), 'thumb'),
    ],
)
async def test_a_sticker_becomes_a_photo_of_its_file_or_its_thumbnail(
    download: AsyncMock, s: Sticker, file_id: str
):
    photo = await StickerPayload(s).with_input()
    assert isinstance(photo, PhotoPayload)
    assert photo.content == b'image'
    download.assert_awaited_once_with(file_id)


async def test_an_animated_sticker_without_a_thumbnail_has_no_photo(download: AsyncMock):
    assert await StickerPayload(sticker(animated=True, thumbnail=False)).with_input() is None


@pytest.mark.parametrize(('path', 'shown'), [('stickers/a.webp', True), ('stickers/a.tgs', False)])
async def test_a_sticker_by_its_file_id_becomes_a_photo_only_when_static(
    monkeypatch: pytest.MonkeyPatch, path: str, shown: bool
):
    file = MagicMock(file_path=path, download_as_bytearray=AsyncMock(return_value=bytearray(b'i')))
    monkeypatch.setattr(payload.bot, 'get_file', AsyncMock(return_value=file))
    photo = await StickerPayload('file').with_input()
    assert (photo is not None and photo.content == b'i') == shown


async def test_a_file_of_a_sticker_is_its_own_photo():
    photo = await StickerPayload(Path('a.webp')).with_input()
    assert isinstance(photo, PhotoPayload)
    assert photo.content == Path('a.webp')


async def test_media_with_input_media_is_itself_and_a_voice_message_has_none():
    photo = PhotoPayload(Path('a.png'))
    assert await photo.with_input() is photo
    assert await VoicePayload('v').with_input() is None


@pytest.mark.parametrize('reply_to', [None, 9])
async def test_sent_media_replies_to_the_message_it_names(
    monkeypatch: pytest.MonkeyPatch, reply_to: int | None
):
    monkeypatch.setattr(payload.bot, 'send_photo', send := AsyncMock())
    await PhotoPayload(b'x').send(1, message_thread_id=3, reply_to=reply_to)
    quote = send.call_args.kwargs['reply_parameters']
    assert (None if quote is None else quote.message_id) == reply_to
    assert send.call_args.kwargs['message_thread_id'] == 3


def test_the_input_media_of_a_video_uploads_its_files():
    video = VideoPayload(b'video', thumbnail=b'thumbnail', cover=b'cover').as_input_now()
    data = RequestData([RequestParameter.from_input('media', video)])
    assert data.json_parameters
    assert len(data.multipart_data) == 2
