import os

from typing import TYPE_CHECKING

from aiohttp import ClientTimeout
from ptbcontrib.aiohttp_request import AiohttpRequest
from telegram.ext import Application, ApplicationBuilder, ContextTypes

from . import env
from .env import log
from .request import Request

if TYPE_CHECKING:
    from telegram import Bot


async def _post_init(app: Application):
    if n := (await app.bot.get_webhook_info()).pending_update_count:
        log.warning('Dropping %d pending updates', n)
    await app.bot.delete_webhook(drop_pending_updates=True)
    await env.driver.post_init()


async def _post_stop(_: Application):
    await env.driver.post_stop()


async def handle_error(update, context: ContextTypes.DEFAULT_TYPE):
    env.driver.on_error(context.error)


def _build_app() -> Application:
    timeout = ClientTimeout(total=30)
    builder = (
        ApplicationBuilder()
        .token(os.environ['TELEGRAM_BOT_TOKEN'])
        # Telegram may take minutes to accept a large upload.
        .request(Request(connection_pool_size=5, client_timeout=timeout, media_total_timeout=600))
        .get_updates_request(AiohttpRequest(connection_pool_size=5, client_timeout=timeout))
        .concurrent_updates(True)
        .post_init(_post_init)
        .post_stop(_post_stop)
    )

    # Looks like http://127.0.0.1:8081, with or without a trailing slash.
    if url := os.environ.get('LOCAL_SERVER'):
        log.info('Using local server: %s', url)
        url = url.removesuffix('/')
        builder = builder.base_url(f'{url}/bot').base_file_url(f'{url}/file/bot')

    if os.environ.get('LOCAL_MODE'):
        log.debug('Running in local mode')
        builder = builder.local_mode(True)

    app = builder.build()
    app.add_error_handler(handle_error)
    return app


app = _build_app()

bot: Bot = app.bot
create_task = app.create_task

# A Bot API server lifts the 50 MB limit only when it runs with `--local`.
UPLOAD_LIMIT = (2000 if bot.local_mode else 50) << 20
