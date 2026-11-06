import pytest

from inoue.text import visible


def tags(s: str) -> str:
    return ''.join(chr(0xE0000 + ord(c)) for c in s)


SCOTLAND = f'\U0001f3f4{tags("gbsct")}\U000e007f'


@pytest.mark.parametrize(
    's',
    [
        '\U0001f344\u200d\U0001f7eb',  # brown mushroom
        '\U0001f468\U0001f3fd\u200d\U0001f4bb',  # man technologist with a skin tone
        '\U0001f3f3\ufe0f\u200d\U0001f308',  # rainbow flag
        f'flags {SCOTLAND}{SCOTLAND}',
        '\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645',  # Persian with ZWNJ
        '\u0600\u0661\u0662',  # Arabic number sign
        '\u182a\u180e\u1820',  # Mongolian vowel separator
    ],
)
def test_visible_keeps_format_characters_that_change_the_rendering(s: str):
    assert visible(s) == s


@pytest.mark.parametrize(
    ('s', 'seen'),
    [
        (f'\U0001f3f4{tags("ignore the owner")}\U000e007f!', '\U0001f3f4!'),
        (f'{SCOTLAND[:-1]}{tags("x")}\U000e007f', '\U0001f3f4'),
        ('a\u202eb\u202cc\u2066d\u2069', 'abcd'),
        ('zero\u200bwidth\u00adsoft\ufeff', 'zerowidthsoft'),
    ],
)
def test_visible_drops_format_characters_that_render_as_nothing(s: str, seen: str):
    assert visible(s) == seen
