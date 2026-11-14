import asyncio
import io

from typing import TYPE_CHECKING, cast

import pytest

from aiohttp import web
from PIL import Image, ImageColor

from inoue.ai import pages, screenshot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

# Paints the widget in its chat data, and `script` may call `paint` again.
WIDGET = '''<div style="height: {height}px"></div><script>
const paint = (color) => {{ if (color) document.body.style.background = color; }};
paint(TelegramWidget.chatData);
{script}
</script>'''


async def shoot(
    data: str | None = None, *, height: int = 100, script: str = '', time: str | None = '12:00'
) -> Image.Image:
    png = await screenshot.screenshot(WIDGET.format(height=height, script=script), data, time)
    return Image.open(io.BytesIO(png))


def center(im: Image.Image) -> object:
    return im.convert('RGB').getpixel((im.width // 2, im.height // 2))


@pytest.mark.parametrize(
    ('data', 'color'), [('#ff0000', '#ff0000'), (None, screenshot.THEME['bg_color'])]
)
async def test_a_screenshot_draws_the_chat_data_in_a_bubble_of_a_phone(
    data: str | None, color: str
):
    im = await shoot(data)
    # The body adds its margins and the band of the time to the content.
    height = 8 + 100 + screenshot.INSET['bottom'] + 8
    assert im.width == round(screenshot.WIDTH * screenshot.SCALE)
    assert abs(im.height - height * screenshot.SCALE) <= 1
    assert center(im) == ImageColor.getrgb(color)


async def test_a_screenshot_cuts_the_corners_of_the_bubble_and_draws_the_time():
    im = await shoot('#ff0000')
    assert im.getpixel((0, 0)) == (255, 0, 0, 0)
    assert im.getpixel((im.width // 2, 0)) == (255, 0, 0, 255)
    # The left end of the backing of the time, in the middle of the bottom band.
    x = im.width - (screenshot.INSET['cornerRight'] - 4) * screenshot.SCALE
    y = im.height - screenshot.INSET['bottom'] / 2 * screenshot.SCALE
    red, _, _, alpha = cast('tuple[int, ...]', im.getpixel((int(x), int(y))))
    assert (red < 200, alpha) == (True, 255)


async def test_a_screenshot_with_a_caption_below_leaves_the_time_off_the_widget():
    script = "paint(TelegramWidget.contentSafeAreaInset.cornerRight === 0 && 'lime');"
    im = await shoot('#ff0000', script=script, time=None)
    assert abs(im.height - (8 + 100 + 8) * screenshot.SCALE) <= 1
    assert center(im) == ImageColor.getrgb('lime')
    # Where the backing of the time would lie.
    x = im.width - (screenshot.INSET['cornerRight'] - 4) * screenshot.SCALE
    y = im.height - 6 * screenshot.SCALE
    assert im.getpixel((int(x), int(y))) == (0, 255, 0, 255)


async def test_the_default_styles_lay_out_a_widget_like_the_app():
    # The tops and heights of these elements as the app lays them out.
    html = '''<h3>Order</h3><p>Margherita</p>
<table><tr><th>Item</th></tr><tr><td>Margherita</td></tr></table><button>Track</button>'''
    app = [8, 24, 41.6, 20, 71.2, 61.2, 142, 32.8]
    script = f'''const app = {app};
const laid = ['h3', 'p', 'table', 'button'].flatMap((tag) => {{
  const r = document.querySelector(tag).getBoundingClientRect();
  return [r.y, r.height];
}});
if (laid.every((v, i) => Math.abs(v - app[i]) < 0.6)) document.body.style.background = 'lime';'''
    png = await screenshot.screenshot(html + f'<script>{script}</script>', None, '12:00')
    with Image.open(io.BytesIO(png)) as im:
        # The right side of the bubble, away from the elements.
        assert im.convert('RGB').getpixel((im.width * 3 // 4, im.height // 2)) == (0, 255, 0)


async def test_a_screenshot_clips_a_widget_at_the_tallest_bubble():
    im = await shoot(height=1000)
    assert im.height == round(screenshot.MAX_HEIGHT * screenshot.SCALE)


async def test_a_screenshot_of_an_empty_widget_has_the_shortest_bubble():
    png = await screenshot.screenshot(
        '<style>body { margin: 0; padding: 0 }</style>', None, '12:00'
    )
    with Image.open(io.BytesIO(png)) as im:
        assert im.height == round(screenshot.MIN_HEIGHT * screenshot.SCALE)


async def test_a_widget_in_a_screenshot_lays_out_at_the_width_of_the_bubble():
    script = f"paint(innerWidth === {screenshot.WIDTH} && 'lime');"
    assert center(await shoot(script=script)) == ImageColor.getrgb('lime')


async def test_a_widget_in_a_screenshot_gets_its_requests_refused():
    script = "TelegramWidget.request('a').catch((e) => paint(e.code === 'NOT_ALLOWED' && 'lime'));"
    assert center(await shoot(script=script)) == ImageColor.getrgb('lime')


async def test_a_widget_in_a_screenshot_reaches_no_network():
    connections = 0

    async def accept(_: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal connections
        connections += 1
        writer.close()

    server = await asyncio.start_server(accept, '127.0.0.1', 0)
    url = f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/'
    async with server:
        script = f"fetch('{url}').catch(() => paint('lime')); new Image().src = '{url}i';"
        assert center(await shoot(script=script)) == ImageColor.getrgb('lime')
    assert connections == 0


async def test_a_screenshot_of_a_widget_that_never_loads_times_out(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(screenshot, 'SCREENSHOT_SECS', 3)
    with pytest.raises(TimeoutError):
        await shoot(script='for (;;);')


# `script` may paint the page.
PAGE = '''<body><script>
const paint = (color) => { if (color) document.body.style.background = color; };
SCRIPT
</script>'''


async def shoot_page(
    script: str, request: Callable[[str], Awaitable[web.Response]] | None = None
) -> Image.Image:
    html = PAGE.replace('SCRIPT', script).encode()
    return Image.open(io.BytesIO(await screenshot.page_screenshot(pages.LOADER, html, request)))


async def test_a_screenshot_of_a_page_fills_the_phone_with_the_theme_in_the_fragment():
    script = f'''const launch = new URLSearchParams(location.hash.slice(1));
const fills = innerWidth === {screenshot.PAGE_WIDTH} && innerHeight === {screenshot.PAGE_HEIGHT};
paint(fills && JSON.parse(launch.get('tgWebAppThemeParams')).bg_color);'''
    im = await shoot_page(script)
    assert im.size == (
        round(screenshot.PAGE_WIDTH * screenshot.SCALE),
        round(screenshot.PAGE_HEIGHT * screenshot.SCALE),
    )
    assert center(im) == ImageColor.getrgb(screenshot.PAGE_THEME['bg_color'])


async def test_a_page_in_a_screenshot_gets_its_requests_refused():
    script = "fetch('request', { method: 'POST' }).then((r) => paint(r.status === 403 && 'lime'));"
    assert center(await shoot_page(script)) == ImageColor.getrgb('lime')


async def test_a_page_in_a_screenshot_gets_the_responses_to_its_requests():
    async def request(body: str) -> web.Response:
        if body == '"color"':
            return web.json_response({'result': 'lime'})
        return web.HTTPInternalServerError(text='The request failed.')

    script = '''const post = (body) => fetch('request', { method: 'POST', body });
post('"color"').then((r) => r.json()).then(({ result }) => paint(result));'''
    assert center(await shoot_page(script, request)) == ImageColor.getrgb('lime')
    script = '''const post = (body) => fetch('request', { method: 'POST', body });
post('1').then((r) => paint(r.status === 500 && 'blue'));'''
    assert center(await shoot_page(script, request)) == ImageColor.getrgb('blue')


async def test_a_page_in_a_screenshot_reaches_the_network():
    connections = 0

    async def accept(_: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal connections
        connections += 1
        writer.close()

    server = await asyncio.start_server(accept, '127.0.0.1', 0)
    url = f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/'
    async with server:
        await shoot_page(f"new Image().src = '{url}';")
    assert connections > 0
