import asyncio
import io
import json

from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING
from urllib.parse import urlencode, urlsplit

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from aiohttp import web
    from playwright.async_api import Page, Route

# The Telegram Android app gives a widget these on a phone, in a dark theme.
WIDTH = 396
SCALE = 2.625
THEME = {
    'accent_text_color': '#79c4fc',
    'bg_color': '#232e3b',
    'bottom_bar_bg_color': '#2b3c4d',
    'button_color': '#229af0',
    'button_text_color': '#ffffff',
    'destructive_text_color': '#ee686f',
    'header_bg_color': '#2b3c4d',
    'hint_color': '#728290',
    'link_color': '#79c4fc',
    'secondary_bg_color': '#2b3c4d',
    'section_bg_color': '#232e3b',
    'section_header_text_color': '#79c4fc',
    'section_separator_color': '#3c4651',
    'subtitle_text_color': '#728290',
    'text_color': '#fafafa',
}
# Without a caption below the widget, the time of the message covers the right
# corner of the bottom band.
INSET = {'top': 0, 'right': 0, 'bottom': 24, 'left': 0, 'cornerLeft': 0, 'cornerRight': 55}
# A bubble is 50 to 600 pixels tall, and the viewport clips the rest.
MIN_HEIGHT = 50
MAX_HEIGHT = 600
# The default radius of the corners of a bubble, which clip the widget.
RADIUS = 17
# The app draws the time on a backing in the right corner of the bottom band.
TIME_BACKING = (0, 0, 0, 100)
# The widget's scripts run this long before the screenshot.
SETTLE_SECS = 1
SCREENSHOT_SECS = 10

# The app sets the variables on the root inline and `!important`, and its
# default styles, which these copy from the styles that it computes, lose to any
# rule of the widget.
_VARIABLES = {
    **{f'theme-{k.replace('_', '-')}': v for k, v in THEME.items()},
    'color-scheme': 'dark',
    'text-font-size': '16px',
    'text-line-height': '1.25',
    'text-padding': '8px 9px',
}
_STYLE = '''
:where(:root) { color-scheme: dark; }
:where(body) {
  margin: var(--tg-text-padding);
  padding-bottom: var(--tg-content-safe-area-inset-bottom);
  color: var(--tg-theme-text-color);
  font: var(--tg-text-font-size) / var(--tg-text-line-height) system-ui, sans-serif;
}
:where(a) { color: var(--tg-theme-link-color); }
:where(hr) { border: 0; border-top: 1px solid var(--tg-theme-section-separator-color); }
:where(h3) { margin: 0 0 0.35em; font-size: 1.2em; font-weight: 600; }
:where(p) { margin: 0.6em 0; }
:where(table) { margin: 0.6em 0; border-collapse: collapse; border-spacing: 0; }
:where(th, td) {
  padding: 0.3em 0.6em 0.3em 0;
  border-bottom: 1px solid var(--tg-theme-section-separator-color);
  text-align: start;
}
:where(th) { font-weight: 600; }
:where(button) {
  border: 0;
  border-radius: 8px;
  padding: 8px 14px;
  background: rgb(51 144 236 / 0.12);
  color: rgb(51 144 236);
  font: inherit;
  font-size: 14px;
  font-weight: 500;
  line-height: 1.2;
}
</style>'''

# A widget in the screenshot is visible and may send no requests.
_STAND_IN = '''(setup) => {
  const refused = () => Promise.reject(
    Object.assign(new Error('NOT_ALLOWED'), { name: 'WidgetRequestError', code: 'NOT_ALLOWED' }));
  const haptics = {
    impactOccurred() { return this; },
    notificationOccurred() { return this; },
    selectionChanged() { return this; },
  };
  return {
    profile: 1, isProfileAtLeast: (n) => typeof n === 'number' && n <= 1,
    colorScheme: 'dark', themeParams: Object.freeze(setup.theme), isActive: true,
    isPreview: false, isForward: false, chatType: 'private', viewer: null, publicData: null,
    chatData: setup.data, wallet: null, HapticFeedback: haptics,
    contentSafeAreaInset: Object.freeze(setup.inset),
    onEvent() {}, offEvent() {}, ready() {}, setResizeAnchor() {}, watchPublicData() {},
    unwatchPublicData() {}, openLink() {}, openTelegramLink() {}, copyText() {}, request: refused,
  };
}'''

SCREENSHOT = (
    'A screenshot of this widget in headless Chromium imitating the Telegram app on a phone. '
    'The app may show it differently.'
)

PAGE_SCREENSHOT = (
    'A screenshot of the first screen of this page in headless Chromium imitating the Telegram '
    'app on a phone. The app may show it differently.'
)
REFUSED = ' The requests of this page got the status 403, since another agent published it.'

# The Telegram Android app gives a Mini App these on the phone, in a dark theme.
PAGE_WIDTH = 417
PAGE_HEIGHT = 859
PAGE_THEME = {
    'accent_text_color': '#64b5ef',
    'bg_color': '#212d3b',
    'bottom_bar_bg_color': '#151e27',
    'button_color': '#229af0',
    'button_text_color': '#ffffff',
    'destructive_text_color': '#ee686f',
    'header_bg_color': '#242d39',
    'hint_color': '#7d8b99',
    'link_color': '#5eabe1',
    'secondary_bg_color': '#151e27',
    'section_bg_color': '#1d2733',
    'section_header_text_color': '#79c4fc',
    'section_separator_color': '#0d1218',
    'subtitle_text_color': '#7b8790',
    'text_color': '#ffffff',
}
# A page that keeps a connection open is shown after this long.
IDLE_SECS = 5
_PAGE_URL = 'https://page.invalid/'
# The app passes these to a Mini App in the fragment, where the script of
# Telegram reads them.
_LAUNCH = urlencode(
    {
        'tgWebAppData': '',
        'tgWebAppVersion': '9.6',
        'tgWebAppPlatform': 'android',
        'tgWebAppThemeParams': json.dumps(PAGE_THEME),
    }
)


@asynccontextmanager
async def _phone(width: int, height: int) -> AsyncGenerator[Page]:
    '''A page of headless Chromium with the screen of the phone, which closes
    `SCREENSHOT_SECS` later at most.'''
    async with asyncio.timeout(SCREENSHOT_SECS), async_playwright() as p:
        browser = await p.chromium.launch()
        yield await browser.new_page(
            viewport={'width': width, 'height': height},
            device_scale_factor=SCALE,
            color_scheme='dark',
        )


async def page_screenshot(
    loader: bytes, html: bytes, request: Callable[[str], Awaitable[web.Response]] | None
) -> bytes:
    '''A PNG screenshot of the first screen of the page of `html`, which the
    document `loader` fetches as in the app, drawn by headless Chromium with
    the theme of the phone. The page reaches the network, and `request`
    responds to the body of each request that it sends to the bot, which
    refuses them for None.'''

    async def load(route: Route):
        match urlsplit(route.request.url).path, route.request.method:
            case '/', 'GET':
                await route.fulfill(body=loader, content_type='text/html; charset=utf-8')
            case '/page', 'POST':
                await route.fulfill(body=html, content_type='text/html; charset=utf-8')
            case '/request', 'POST' if request is not None:
                r = await request(route.request.post_data or '')
                await route.fulfill(status=r.status, body=r.text, content_type=r.content_type)
            case _:
                await route.fulfill(status=403, body='A screenshot sends no requests.')

    async with _phone(PAGE_WIDTH, PAGE_HEIGHT) as page:
        await page.route(f'{_PAGE_URL}**', load)
        await page.goto(f'{_PAGE_URL}#{_LAUNCH}')
        with suppress(PlaywrightTimeoutError):
            await page.wait_for_load_state('networkidle', timeout=IDLE_SECS * 1000)
        await asyncio.sleep(SETTLE_SECS)
        return await page.screenshot()


# Widgets have no network, so the page loads only itself.
_URL = 'https://widget.invalid/'


async def screenshot(html: str, data: str | None, time: str | None) -> bytes:
    '''A PNG screenshot of the widget of `html` with the chat data `data`, drawn
    by headless Chromium in a bubble of a message sent at `time`, or of a
    message with a caption below the widget for None.'''
    inset = INSET if time is not None else dict.fromkeys(INSET, 0)
    setup = json.dumps({'theme': THEME, 'data': data, 'inset': inset})
    variables = {
        **_VARIABLES,
        'content-safe-area-inset-bottom': f'{inset['bottom']}px',
        'content-safe-area-corner-right': f'{inset['cornerRight']}px',
    }
    root = ' '.join(f'--tg-{k}: {v} !important;' for k, v in variables.items())
    document = f'<!doctype html><style>:root {{ {root} }}{_STYLE}{html}'

    async def load(route: Route):
        if route.request.url == _URL:
            await route.fulfill(body=document, content_type='text/html; charset=utf-8')
        else:
            await route.abort()

    async with _phone(WIDTH, MAX_HEIGHT) as page:
        await page.add_init_script(f'window.TelegramWidget = ({_STAND_IN})({setup});')
        await page.route('**/*', load)
        await page.goto(_URL)
        await asyncio.sleep(SETTLE_SECS)
        height = await page.evaluate(
            'Math.ceil(document.documentElement.getBoundingClientRect().height)'
        )
        png = await page.screenshot(
            clip={'x': 0, 'y': 0, 'width': WIDTH, 'height': max(height, MIN_HEIGHT)},
            omit_background=True,
        )
    return await asyncio.to_thread(_bubble, png, time)


def _bubble(png: bytes, time: str | None) -> bytes:
    '''The screenshot `png` over the color of the bubble, with `time` over it
    and the corners of the bubble cut away.'''
    with Image.open(io.BytesIO(png)) as shot:
        im = Image.alpha_composite(
            Image.new('RGBA', shot.size, THEME['bg_color']), shot.convert('RGBA')
        )
    w, h = im.size
    if time is not None:
        left, top = w - INSET['cornerRight'] * SCALE, h - INSET['bottom'] * SCALE
        margin = 3 * SCALE
        backing = (left + margin, top + margin, w - margin, h - margin)
        overlay = Image.new('RGBA', im.size)
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle(backing, (backing[3] - backing[1]) / 2, TIME_BACKING)
        font = ImageFont.load_default(12 * SCALE)
        center = ((backing[0] + backing[2]) / 2, (backing[1] + backing[3]) / 2)
        draw.text(center, time, 'white', font, 'mm')
        im = Image.alpha_composite(im, overlay)
    # The mask is drawn four times as large and shrunk to smooth its edges.
    mask = Image.new('L', (w * 4, h * 4))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), RADIUS * SCALE * 4, 255)
    im.putalpha(mask.resize(im.size, Image.Resampling.LANCZOS))
    out = io.BytesIO()
    im.save(out, 'PNG')
    return out.getvalue()
