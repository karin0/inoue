import re

from dataclasses import dataclass

# A word that asks for the voice of a URL, which `extract_url` also writes for
# the `voice://` scheme.
VOICE = 'voice'

CROP_RE = re.compile(r'((?:\d+:){0,2}\d+(?:\.\d+)?)?-((?:\d+:){0,2}\d+(?:\.\d+)?)?')
NIGHTCORE_RE = re.compile(r'(?:nc|nightcore)=?(\d+(?:\.\d+)?)?')
FLAGS_RE = re.compile(r'(?:(\d+)k)?([Qqsd]*)')


def parse_time(s: str) -> float:
    parts = s.split(':')
    match len(parts):
        case 1:
            return float(parts[0])
        case 2:
            return int(parts[0]) * 60 + float(parts[1])
        case _:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


@dataclass(frozen=True, slots=True)
class VoiceArgs:
    speed: float = 1
    start_time: float | None = None
    end_time: float | None = None
    bitrate_k: int = 0
    flags: str = ''

    def quality(self, host: bool) -> bool:
        '''Whether the encoding steps the bitrate up with extra passes, which the host
        gets unless `Q` turns it off, and anyone else only with `q`.'''
        return 'Q' not in self.flags if host else 'q' in self.flags

    @property
    def quiet(self) -> bool:
        return 's' in self.flags

    @property
    def drum(self) -> bool:
        return 'd' in self.flags

    def __str__(self) -> str:
        '''The words that `parse_voice_args` reads back into these arguments.'''
        words = []
        if self.speed != 1:
            words.append(f'nc{self.speed:g}')
        if self.start_time is not None or self.end_time is not None:
            words.append(f'{_seconds(self.start_time)}-{_seconds(self.end_time)}')
        if self.bitrate_k or self.flags:
            words.append(f'{self.bitrate_k}k{self.flags}' if self.bitrate_k else self.flags)
        return ' '.join(words)


def _seconds(t: float | None) -> str:
    return '' if t is None else f'{t:g}'


def parse_voice_args(arg: str) -> VoiceArgs | None:
    speed = 1
    start_time = end_time = None
    bitrate_k = 0
    flags = ''
    for word in arg.split():
        if word == VOICE:
            continue
        if m := NIGHTCORE_RE.fullmatch(word):
            speed = float(m[1]) if m[1] else 1.5
        elif word == 'drum':
            flags += 'd'
        elif (m := CROP_RE.fullmatch(word)) and (m[1] or m[2]):
            start_time = parse_time(m[1]) if m[1] else None
            end_time = parse_time(m[2]) if m[2] else None
        elif m := FLAGS_RE.fullmatch(word):
            if m[1]:
                bitrate_k = int(m[1])
            flags += m[2]
        else:
            return None
    return VoiceArgs(speed, start_time, end_time, bitrate_k, flags)
