from typing import TYPE_CHECKING

from .links import extract_url
from .sticker import STICKER_WORDS, StickerRequest, sticker_media
from .voice import VoiceRequest, voice_media
from .voice_args import VoiceArgs, parse_voice_args
from .ytdlp import SILENT, VideoRequest

if TYPE_CHECKING:
    from telegram import Message

# A word after a URL that asks for its video without the URL as the caption of
# an inline result.
QUIET = 'q'

type Request = VideoRequest | VoiceRequest | StickerRequest


def classify_link(text: str) -> VideoRequest | VoiceRequest | None:
    '''The request of a URL in `text`, which is its video when the URL stands alone
    or with only `q` and `s`, and its voice for `voice` or the parameters of a
    voice conversion.'''
    if (parsed := extract_url(text)) is None:
        return None
    url, rest = parsed
    if (words := set(rest.split())) <= {QUIET, SILENT}:
        return VideoRequest(url, silent=SILENT in words)
    if (args := parse_voice_args(rest)) is None:
        return None
    return VoiceRequest(url, args)


def classify(msg: Message, text: str, *, chatting: bool) -> Request | None:
    '''The conversion that `text` asks for, alone or with the media that `msg`
    carries or replies to. The media of `msg` converts whatever its caption says,
    since a forwarded media keeps its author's caption, unless `chatting` sends a
    text that asks for nothing to Claude.'''
    args = parse_voice_args(text)
    words = text.split()
    sticker = STICKER_WORDS.issuperset(words)
    if (source := voice_media(msg)) is not None:
        if args is None and chatting:
            return None
        return VoiceRequest(source, VoiceArgs() if args is None else args)
    if (media := sticker_media(msg)) is not None:
        if not sticker and chatting:
            return None
        return StickerRequest.of(media, words)
    if (link := classify_link(text)) is not None:
        return link
    if (replied := msg.reply_to_message) is not None:
        if (source := voice_media(replied)) is not None and args is not None:
            return VoiceRequest(source, args)
        if (media := sticker_media(replied)) is not None and sticker:
            return StickerRequest.of(media, words)
    return None


def remarks_on_media(msg: Message) -> bool:
    '''Whether `msg` replies to media, so a text that asks for nothing talks about the
    media.'''
    return (replied := msg.reply_to_message) is not None and (
        voice_media(replied) is not None or sticker_media(replied) is not None
    )
