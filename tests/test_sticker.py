import gzip

from typing import TYPE_CHECKING

import pytest

from PIL import Image, ImageSequence

from inoue import sticker
from tests.fakes import tgs

if TYPE_CHECKING:
    from pathlib import Path


async def test_an_animated_sticker_becomes_a_gif_that_keeps_its_timing(tmp_path: Path):
    path = tmp_path / 'a.tgs'
    path.write_bytes(tgs('red', 'blue'))
    gif = tmp_path / 'a.gif'
    gif.write_bytes(await sticker.tgs_to_gif(str(path)))
    with Image.open(gif) as im:
        assert im.size == (sticker.STICKER_SIDE, sticker.STICKER_SIDE)
        # gifski joins equal frames into one that lasts as long as they do.
        shown = [
            (f.convert('RGB').getpixel((256, 256)), f.info['duration'])
            for f in ImageSequence.Iterator(im)
        ]
    assert shown == [((255, 0, 0), 1000), ((0, 0, 255), 1000)]


@pytest.mark.parametrize('data', [b'{}', b'garbage'])
def test_an_animated_sticker_that_rlottie_cannot_read_fails(data: bytes):
    with pytest.raises(ValueError, match='not a Lottie animation'):
        sticker.open_tgs(gzip.compress(data))
