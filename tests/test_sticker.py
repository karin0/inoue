import gzip
import sys

from io import BytesIO
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

from PIL import Image, ImageSequence

from inoue import sticker
from tests.fakes import tgs

if TYPE_CHECKING:
    from pathlib import Path


def _cutout(keep: tuple[float, float, float, float] | None):
    '''A `rembg` whose `remove` keeps the fraction `keep` of the image, as
    (left, upper, right, lower), and clears the rest.'''

    def remove(img: Image.Image) -> Image.Image:
        out = Image.new('RGBA', img.size)
        if keep is not None:
            w, h = img.size
            box = (int(keep[0] * w), int(keep[1] * h), int(keep[2] * w), int(keep[3] * h))
            out.paste(img.convert('RGBA').crop(box), box)
        return out

    module = ModuleType('rembg')
    vars(module)['remove'] = remove
    return module


@pytest.mark.parametrize(('keep', 'size'), [((0.2, 0.4, 0.8, 0.6), (512, 171)), (None, (512, 512))])
def test_rembg_crops_the_transparent_border_before_the_sticker_is_scaled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep: tuple[float, float, float, float] | None,
    size: tuple[int, int],
):
    monkeypatch.setitem(sys.modules, 'rembg', _cutout(keep))
    path = tmp_path / 'a.png'
    Image.new('RGB', (1000, 1000), 'red').save(path)
    with Image.open(BytesIO(sticker.to_webp(str(path), rembg=True, fill=False))) as im:
        assert im.size == size
        if keep is not None:
            assert im.convert('RGBA').getchannel('A').getbbox() == (0, 0, *size)


@pytest.mark.parametrize(
    ('source', 'fill', 'size'),
    [
        ((1000, 400), False, (512, 205)),
        ((100, 40), False, (100, 40)),
        ((1000, 400), True, (512, 205)),
        ((100, 40), True, (512, 205)),
    ],
)
def test_only_fill_scales_a_small_static_sticker_up_to_512_px(
    tmp_path: Path, source: tuple[int, int], fill: bool, size: tuple[int, int]
):
    path = tmp_path / 'a.png'
    Image.new('RGB', source, 'red').save(path)
    with Image.open(BytesIO(sticker.to_webp(str(path), rembg=False, fill=fill))) as im:
        assert im.size == size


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
