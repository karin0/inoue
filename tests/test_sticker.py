import gzip
import os

from typing import TYPE_CHECKING

import pytest

from inoue import sticker

if TYPE_CHECKING:
    from pathlib import Path

# Each fake writes its arguments to stdout. The fake lottie_to_png fails, as the
# real one does, on an output directory that does not exist, and writes its
# frames out of order.
LOTTIE_TO_PNG = '''#!/bin/sh
out=$(eval echo "\\${$(($# - 1))}")
[ -d "$out" ] || exit 139
for n in 002 000 001; do : > "$out/$n.png"; done
'''
GIFSKI = '''#!/bin/sh
for a; do basename -- "$a"; done
'''
FAILING = '''#!/bin/sh
echo 'can not open lottie file' >&2
exit 134
'''


def install(bin: Path, name: str, script: str):
    path = bin / name
    path.write_text(script)
    path.chmod(0o755)


@pytest.fixture
def tgs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    bin = tmp_path / 'bin'
    bin.mkdir()
    monkeypatch.setenv('PATH', f'{bin}{os.pathsep}{os.environ["PATH"]}')
    install(bin, sticker.LOTTIE_TO_PNG, LOTTIE_TO_PNG)
    install(bin, sticker.GIFSKI, GIFSKI)
    path = tmp_path / 'a.tgs'
    path.write_bytes(gzip.compress(b'{}'))
    return str(path)


async def test_an_animated_sticker_becomes_a_gif_of_its_frames_in_order(tgs: str):
    out = (await sticker.tgs_to_gif(tgs, 10)).decode().split()
    assert out[out.index('--fps') + 1] == '10'
    assert out[-3:] == ['000.png', '001.png', '002.png']


async def test_a_failed_render_fails_with_its_error(tgs: str, tmp_path: Path):
    install(tmp_path / 'bin', sticker.LOTTIE_TO_PNG, FAILING)
    with pytest.raises(RuntimeError, match='lottie_to_png failed: can not open lottie file'):
        await sticker.tgs_to_gif(tgs)
