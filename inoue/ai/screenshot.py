import asyncio
import io
import json

from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright

if TYPE_CHECKING:
    from playwright.async_api import Route

# The Telegram Android app gives a widget these on a phone, in a dark theme,
# for a message without a caption below the widget.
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
# The time of the message covers the right corner of the bottom band.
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
_STYLE = f'''<!doctype html><style>
:root {{
  {' '.join(f'--tg-theme-{k.replace('_', '-')}: {v} !important;' for k, v in THEME.items())}
  --tg-color-scheme: dark !important;
  --tg-text-font-size: 16px !important;
  --tg-text-line-height: 1.25 !important;
  --tg-text-padding: 8px 9px !important;
  --tg-content-safe-area-inset-bottom: {INSET['bottom']}px !important;
  --tg-content-safe-area-corner-right: {INSET['cornerRight']}px !important;
}}
:where(:root) {{ color-scheme: dark; }}
:where(body) {{
  margin: var(--tg-text-padding);
  padding-bottom: var(--tg-content-safe-area-inset-bottom);
  color: var(--tg-theme-text-color);
  font: var(--tg-text-font-size) / var(--tg-text-line-height) system-ui, sans-serif;
}}
:where(a) {{ color: var(--tg-theme-link-color); }}
:where(hr) {{ border: 0; border-top: 1px solid var(--tg-theme-section-separator-color); }}
:where(h3) {{ margin: 0 0 0.35em; font-size: 1.2em; font-weight: 600; }}
:where(p) {{ margin: 0.6em 0; }}
:where(table) {{ margin: 0.6em 0; border-collapse: collapse; border-spacing: 0; }}
:where(th, td) {{
  padding: 0.3em 0.6em 0.3em 0;
  border-bottom: 1px solid var(--tg-theme-section-separator-color);
  text-align: start;
}}
:where(th) {{ font-weight: 600; }}
:where(button) {{
  border: 0;
  border-radius: 8px;
  padding: 8px 14px;
  background: rgb(51 144 236 / 0.12);
  color: rgb(51 144 236);
  font: inherit;
  font-size: 14px;
  font-weight: 500;
  line-height: 1.2;
}}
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

# Widgets have no network, so the page loads only itself.
_URL = 'https://widget.invalid/'


async def screenshot(html: str, data: str | None, time: str) -> bytes:
    '''A PNG screenshot of the widget of `html` with the chat data `data`, drawn
    by headless Chromium in a bubble of a message sent at `time`.'''
    setup = json.dumps({'theme': THEME, 'data': data, 'inset': INSET})

    async def load(route: Route):
        if route.request.url == _URL:
            await route.fulfill(body=_STYLE + html, content_type='text/html; charset=utf-8')
        else:
            await route.abort()

    async with asyncio.timeout(SCREENSHOT_SECS), async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(
            viewport={'width': WIDTH, 'height': MAX_HEIGHT},
            device_scale_factor=SCALE,
            color_scheme='dark',
        )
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


def _bubble(png: bytes, time: str) -> bytes:
    '''The screenshot `png` over the color of the bubble, with the time over it
    and the corners of the bubble cut away.'''
    with Image.open(io.BytesIO(png)) as shot:
        im = Image.alpha_composite(
            Image.new('RGBA', shot.size, THEME['bg_color']), shot.convert('RGBA')
        )
    w, h = im.size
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
