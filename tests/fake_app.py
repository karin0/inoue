'''Stand-in for `bot.app`, which builds a Telegram client at import time.'''

from unittest.mock import MagicMock

app = MagicMock(name='app')
bot = MagicMock(name='bot')
UPLOAD_LIMIT = 50 << 20
