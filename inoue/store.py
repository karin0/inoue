import atexit
import json
import logging

from sqlite3 import IntegrityError, connect
from typing import TYPE_CHECKING

from bot import rich_text

from .env import DB_FILE

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

log = logging.getLogger(__name__)


def _rich_text(rich: str | None) -> str | None:
    return None if rich is None else rich_text(json.loads(rich))


class DataStore:
    __slots__ = ('conn',)

    def __init__(self):
        self.conn = connect(DB_FILE, autocommit=False)
        atexit.register(self.conn.close)
        self.conn.create_function('rich_text', 1, _rich_text, deterministic=True)

        with self.conn:
            self.conn.executescript('''CREATE TABLE IF NOT EXISTS Doc (
                    id    INTEGER PRIMARY KEY NOT NULL,
                    name  TEXT    UNIQUE NOT NULL,
                    text  TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS KV (
                    id    INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                    key   TEXT    UNIQUE NOT NULL,
                    value TEXT    NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS KV_fifo
                AFTER INSERT ON KV
                BEGIN
                    DELETE FROM KV WHERE id IN (
                        SELECT id FROM KV ORDER BY id DESC LIMIT -1 OFFSET 1000
                    );
                END;

                CREATE TABLE IF NOT EXISTS Command (
                    id    INTEGER PRIMARY KEY NOT NULL,
                    name  TEXT    UNIQUE NOT NULL,
                    cmd   TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS Media (
                    id         INTEGER PRIMARY KEY NOT NULL,
                    chat_id    INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    title      TEXT    NOT NULL,
                    file_id    TEXT    NOT NULL,
                    saved_at   TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(chat_id, message_id)
                );

                CREATE TABLE IF NOT EXISTS AiSession (
                    chat_id         INTEGER NOT NULL,
                    thread_id       INTEGER NOT NULL,
                    session_id      TEXT,
                    cwd             TEXT    NOT NULL,
                    last_message_id INTEGER,
                    idle_at         INTEGER,
                    idle_guest      INTEGER,
                    agent_id        TEXT,
                    agent_name      TEXT,
                    isolated        INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (chat_id, thread_id)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS AiSession_agent_id
                ON AiSession (chat_id, agent_id);

                CREATE TABLE IF NOT EXISTS AiGrant (
                    id        INTEGER PRIMARY KEY NOT NULL,
                    thread_id INTEGER NOT NULL,
                    chat_id   INTEGER NOT NULL,
                    topic_id  INTEGER NOT NULL,
                    UNIQUE(thread_id, chat_id, topic_id)
                );

                CREATE TABLE IF NOT EXISTS AiChat (
                    chat_id   INTEGER NOT NULL,
                    thread_id INTEGER NOT NULL,
                    PRIMARY KEY (chat_id, thread_id)
                );

                CREATE TABLE IF NOT EXISTS AiSince (
                    chat_id    INTEGER PRIMARY KEY NOT NULL,
                    message_id INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS AiHidden (
                    chat_id    INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    PRIMARY KEY (chat_id, message_id)
                );

                CREATE TABLE IF NOT EXISTS AiStickerPack (
                    name TEXT PRIMARY KEY NOT NULL COLLATE NOCASE
                );

                -- `agent` is the topic of the agent that wrote the note, and
                -- a note of an unknown author has none.
                CREATE TABLE IF NOT EXISTS AiStickerNote (
                    file_unique_id TEXT    NOT NULL,
                    pack           TEXT    NOT NULL,
                    agent          INTEGER,
                    at             INTEGER,
                    note           TEXT    NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS AiStickerNote_author
                ON AiStickerNote (file_unique_id, ifnull(agent, -1));

                -- Each row is a task that the agent of the topic `thread_id`
                -- of the private chat of `USER_ID` set for itself.
                CREATE TABLE IF NOT EXISTS AiTask (
                    id         INTEGER PRIMARY KEY NOT NULL,
                    thread_id  INTEGER NOT NULL,
                    at         INTEGER NOT NULL,
                    note       TEXT    NOT NULL,
                    unattended INTEGER NOT NULL,
                    ephemeral  INTEGER NOT NULL DEFAULT 0
                );

                -- Each row is the recorded message `message` that waits for a
                -- turn of the agent of the topic `thread_id`.
                CREATE TABLE IF NOT EXISTS AiInbox (
                    thread_id INTEGER NOT NULL,
                    message   INTEGER NOT NULL,
                    PRIMARY KEY (thread_id, message)
                );

                -- Each row is a reaction with `emoji` that waits for a turn of
                -- the agent of the topic `thread_id`, to the recorded message
                -- `message` or to the `text` that this bot sent another bot.
                -- The agent of the topic `by_thread` set it, or the agent
                -- `by_agent` of the bot `by_bot`, or `USER_ID` without either.
                CREATE TABLE IF NOT EXISTS AiReaction (
                    id        INTEGER PRIMARY KEY NOT NULL,
                    thread_id INTEGER NOT NULL,
                    at        INTEGER NOT NULL,
                    emoji     TEXT    NOT NULL,
                    message   INTEGER,
                    text      TEXT,
                    by_thread INTEGER,
                    by_bot    INTEGER,
                    by_agent  TEXT,
                    CHECK ((message IS NULL) <> (text IS NULL)),
                    CHECK ((by_bot IS NULL) = (by_agent IS NULL)),
                    CHECK (by_thread IS NULL OR by_bot IS NULL)
                );

                -- `id` numbers the messages in the order of their arrival
                -- across every chat, and never comes again.
                CREATE TABLE IF NOT EXISTS Message (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                    chat_id    INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    thread_id  INTEGER NOT NULL,
                    data       TEXT    NOT NULL,
                    UNIQUE(chat_id, message_id)
                );

                CREATE INDEX IF NOT EXISTS Message_thread ON Message (chat_id, thread_id, id);

                -- `on_request` is the executable that answers the requests of
                -- the widget of the message.
                CREATE TABLE IF NOT EXISTS AiWidget (
                    chat_id    INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    on_request TEXT    NOT NULL,
                    PRIMARY KEY (chat_id, message_id)
                );

                -- `api_id` is the id that the API gave the message of Claude
                -- that the chat message is an answer of.
                CREATE TABLE IF NOT EXISTS AiAnswer (
                    chat_id    INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    api_id     TEXT    NOT NULL,
                    PRIMARY KEY (chat_id, message_id)
                );

                CREATE INDEX IF NOT EXISTS AiAnswer_api ON AiAnswer (chat_id, api_id);

                -- Each row is a channel, a topic of a supergroup or a supergroup
                -- without topics, while `AiMember` holds a member of it, where a
                -- message of a member starts a turn of every other member while
                -- `discussion` is on. A row stays after its last member leaves,
                -- since the record keeps the messages of the topic under its own
                -- ids, which the context of an agent may hold with the `id`.
                -- `/name` gives the channel the `channel_id` that the agents see
                -- in place of the `id`, alike on every bot.
                CREATE TABLE IF NOT EXISTS AiChannel (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                    chat_id    INTEGER NOT NULL,
                    thread_id  INTEGER NOT NULL,
                    discussion INTEGER NOT NULL DEFAULT 0,
                    channel_id TEXT,
                    UNIQUE (chat_id, thread_id)
                );

                CREATE UNIQUE INDEX IF NOT EXISTS AiChannel_channel_id
                ON AiChannel (channel_id);

                -- Each row is the agent of the topic `agent` of the private
                -- chat of `USER_ID` as a member of the channel `channel`.
                CREATE TABLE IF NOT EXISTS AiMember (
                    channel INTEGER NOT NULL,
                    agent   INTEGER NOT NULL,
                    PRIMARY KEY (channel, agent)
                );

                CREATE TABLE IF NOT EXISTS AiPage (
                    id         TEXT    PRIMARY KEY NOT NULL,
                    thread_id  INTEGER NOT NULL,
                    path       TEXT    NOT NULL UNIQUE,
                    on_request TEXT
                );
                ''')
        log.debug('Connected to db: %s', DB_FILE)

    def close(self):
        (f := self.conn.close)()
        atexit.unregister(f)

    def summary(self) -> str:
        n = self.conn.execute('SELECT COUNT(*) FROM Doc').fetchone()[0]
        m = self.conn.execute('SELECT COUNT(*) FROM KV').fetchone()[0]
        c = self.conn.execute('SELECT COUNT(*) FROM Command').fetchone()[0]
        s = self.conn.execute('SELECT COUNT(*) FROM Media').fetchone()[0]
        return f'{n} docs, {m} keys, {c} commands, {s} media'

    def get_doc(self, name: str) -> tuple[int, str] | None:
        cursor = self.conn.execute('SELECT id, text FROM Doc WHERE name = ?', (name,))
        return cursor.fetchone()

    # Works like INSERT OR REPLACE, but returns the replaced records.
    def save_doc(
        self, id: int, name: str, text: str
    ) -> tuple[tuple[str, str] | None, tuple[int, str] | None]:
        with self.conn:
            row_by_id = self.conn.execute(
                'SELECT name, text FROM Doc WHERE id = ?;', (id,)
            ).fetchone()
            if row_by_id and row_by_id[0] == name:
                row_by_name = None
            elif row_by_name := self.get_doc(name):
                self.conn.execute('DELETE FROM Doc WHERE name = ?;', (name,))

            self.conn.execute(
                '''INSERT INTO Doc (id, name, text) VALUES (?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET name = excluded.name, text = excluded.text;''',
                (id, name, text),
            )

        return row_by_id, row_by_name

    def delete_doc(self, id: int) -> tuple[str, str] | None:
        with self.conn:
            if row := self.conn.execute(
                'SELECT name, text FROM Doc WHERE id = ?;', (id,)
            ).fetchone():
                self.conn.execute('DELETE FROM Doc WHERE id = ?;', (id,))

        return row

    def find_docs(self, kws: Sequence[str]) -> Iterable[tuple[int, str, int]]:
        if kws:
            cond = ' OR '.join('name LIKE ?' for _ in kws)
            query = f'SELECT id, name, LENGTH(text) FROM Doc WHERE {cond} ORDER BY id;'  # noqa: S608
            args = tuple(f'%{kw}%' for kw in kws)
            yield from self.conn.execute(query, args)
        else:
            query = 'SELECT id, name, LENGTH(text) FROM Doc ORDER BY id;'
            yield from self.conn.execute(query)

    def delete_docs(self, names: Sequence[str]):
        with self.conn:
            for name in names:
                r = self.conn.execute('DELETE FROM Doc WHERE name = ?;', (name,))
                if not r.rowcount:
                    raise KeyError(name)

    def get(self, key: str, default: str | None = None) -> str | None:
        cursor = self.conn.execute('SELECT value FROM KV WHERE key = ?;', (key,))
        if row := cursor.fetchone():
            return row[0]
        return default

    def __getitem__(self, key: str) -> str:
        if (value := self.get(key)) is not None:
            return value
        raise KeyError(key)

    def __setitem__(self, key: str, value: str):
        with self.conn:
            self.conn.execute(
                '''INSERT INTO KV (key, value) VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value;''',
                (key, value),
            )

    def __delitem__(self, key: str):
        with self.conn:
            r = self.conn.execute('DELETE FROM KV WHERE key = ?;', (key,))
            if r.rowcount == 0:
                raise KeyError(key)

    def discard(self, key: str):
        with self.conn:
            self.conn.execute('DELETE FROM KV WHERE key = ?;', (key,))

    def iter_prefix(self, prefix: str) -> Iterable[str]:
        cursor = self.conn.execute(
            'SELECT key FROM KV WHERE key GLOB ? ORDER BY key;', (prefix + '*',)
        )
        for row in cursor:
            yield row[0]

    def count_prefix(self, prefix: str) -> int:
        cursor = self.conn.execute('SELECT COUNT(*) FROM KV WHERE key GLOB ?;', (prefix + '*',))
        return cursor.fetchone()[0]

    def count_by_prefix(self) -> dict[str, int]:
        '''The number of keys of each prefix, which ends before the first `-`,
        and the keys of `encode_id` that start with `G` share the prefix `G`.'''
        cursor = self.conn.execute(
            '''SELECT CASE WHEN key GLOB 'G*' THEN 'G' ELSE substr(key, 1, instr(key, '-') - 1) END
                   AS prefix, COUNT(*)
               FROM KV GROUP BY prefix ORDER BY prefix;'''
        )
        return dict(cursor.fetchall())

    def get_command(self, name: str) -> str | None:
        cursor = self.conn.execute('SELECT cmd FROM Command WHERE name = ?;', (name,))
        if row := cursor.fetchone():
            return row[0]
        return None

    def set_command(self, name: str, cmd: str):
        with self.conn:
            self.conn.execute(
                '''INSERT INTO Command (name, cmd) VALUES (?, ?)
                ON CONFLICT(name) DO UPDATE SET cmd = excluded.cmd;''',
                (name, cmd),
            )

    def del_command(self, name: str) -> bool:
        with self.conn:
            r = self.conn.execute('DELETE FROM Command WHERE name = ?;', (name,))
            return r.rowcount > 0

    def iter_commands(self) -> Iterable[str]:
        cursor = self.conn.execute('SELECT name FROM Command ORDER BY name;')
        for row in cursor:
            yield row[0]

    def save_media(self, chat_id: int, message_id: int, title: str, file_id: str) -> bool:
        with self.conn:
            existing = self.conn.execute(
                'SELECT 1 FROM Media WHERE chat_id = ? AND message_id = ?;', (chat_id, message_id)
            ).fetchone()
            self.conn.execute(
                '''INSERT INTO Media (chat_id, message_id, title, file_id)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(chat_id, message_id)
                   DO UPDATE SET title = excluded.title, file_id = excluded.file_id;''',
                (chat_id, message_id, title, file_id),
            )
        return not existing

    def get_media(self, id: int) -> tuple[int, int] | None:
        cursor = self.conn.execute('SELECT chat_id, message_id FROM Media WHERE id = ?;', (id,))
        if row := cursor.fetchone():
            return row[0], row[1]

    def random_media(self) -> tuple[int, int] | None:
        cursor = self.conn.execute(
            'SELECT chat_id, message_id FROM Media ORDER BY RANDOM() LIMIT 1;'
        )
        if row := cursor.fetchone():
            return row[0], row[1]
        return None

    def random_media_file_id(self) -> str | None:
        cursor = self.conn.execute('SELECT file_id FROM Media ORDER BY RANDOM() LIMIT 1;')
        if row := cursor.fetchone():
            return row[0]
        return None

    def has_media(self, chat_id: int, message_id: int) -> bool:
        cursor = self.conn.execute(
            'SELECT 1 FROM Media WHERE chat_id = ? AND message_id = ?;', (chat_id, message_id)
        )
        return cursor.fetchone() is not None

    def iter_media(self) -> Iterable[tuple[int, int, int, str, int]]:
        return self.conn.execute(
            'SELECT id, chat_id, message_id, title, unixepoch(saved_at) FROM Media ORDER BY id ASC;'
        )

    def delete_media(self, id: int) -> tuple[int, int, str] | None:
        with self.conn:
            cursor = self.conn.execute(
                'SELECT chat_id, message_id, title FROM Media WHERE id = ?;', (id,)
            )
            if (row := cursor.fetchone()) is not None:
                self.conn.execute('DELETE FROM Media WHERE id = ?;', (id,))
        return row

    def get_ai_session(
        self, chat_id: int, thread_id: int
    ) -> tuple[str | None, str, int | None] | None:
        '''The session id, the directory that the session runs in and the message
        its last turn answered, where a cleared session keeps only its directory.'''
        cursor = self.conn.execute(
            '''SELECT session_id, cwd, last_message_id FROM AiSession
               WHERE chat_id = ? AND thread_id = ?;''',
            (chat_id, thread_id),
        )
        return cursor.fetchone()

    def add_ai_session(self, chat_id: int, thread_id: int, session_id: str, cwd: str):
        with self.conn:
            self.conn.execute(
                '''INSERT INTO AiSession (chat_id, thread_id, session_id, cwd)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT DO UPDATE SET session_id = excluded.session_id;''',
                (chat_id, thread_id, session_id, cwd),
            )

    def set_ai_last_message(self, chat_id: int, thread_id: int, message_id: int):
        '''Moves the latest message that the session has seen up to `message_id`,
        unless it lies there already.'''
        with self.conn:
            self.conn.execute(
                '''UPDATE AiSession SET last_message_id = max(coalesce(last_message_id, 0), ?)
                   WHERE chat_id = ? AND thread_id = ?;''',
                (message_id, chat_id, thread_id),
            )

    def rewind_ai_session(self, chat_id: int, thread_id: int, old: str, new: str):
        '''Moves the topic from the session `old` to `new`, unless it left `old`.'''
        with self.conn:
            self.conn.execute(
                '''UPDATE AiSession SET session_id = ?
                   WHERE chat_id = ? AND thread_id = ? AND session_id = ?;''',
                (new, chat_id, thread_id, old),
            )

    def set_ai_idle(self, chat_id: int, thread_id: int, idle: tuple[int, bool] | None):
        '''Sets the Unix time that the idle timer of the session falls due and
        whether a guest message loaded the session, or clears both.'''
        at, guest = (None, None) if idle is None else idle
        with self.conn:
            self.conn.execute(
                '''UPDATE AiSession SET idle_at = ?, idle_guest = ?
                   WHERE chat_id = ? AND thread_id = ?;''',
                (at, guest, chat_id, thread_id),
            )

    def get_ai_agent_id(self, chat_id: int, thread_id: int) -> str | None:
        '''The agent id that `/name` gave the session of the topic.'''
        row = self.conn.execute(
            'SELECT agent_id FROM AiSession WHERE chat_id = ? AND thread_id = ?;',
            (chat_id, thread_id),
        ).fetchone()
        return None if row is None else row[0]

    def ai_agent_thread(self, chat_id: int, agent_id: str) -> int | None:
        row = self.conn.execute(
            'SELECT thread_id FROM AiSession WHERE chat_id = ? AND agent_id = ?;',
            (chat_id, agent_id),
        ).fetchone()
        return None if row is None else row[0]

    def get_ai_agent_name(self, chat_id: int, thread_id: int) -> str | None:
        '''The name that `/name` or the agent itself gave the agent of the topic.'''
        row = self.conn.execute(
            'SELECT agent_name FROM AiSession WHERE chat_id = ? AND thread_id = ?;',
            (chat_id, thread_id),
        ).fetchone()
        return None if row is None else row[0]

    def set_ai_agent(
        self, chat_id: int, thread_id: int, cwd: str, agent_id: str, agent_name: str | None
    ) -> bool:
        '''Gives the session of the topic the agent id, and the name unless it
        is None, where a topic without a session gets one that runs in `cwd`.
        Returns whether no other topic of the chat has the agent id.'''
        try:
            with self.conn:
                self.conn.execute(
                    '''INSERT INTO AiSession (chat_id, thread_id, cwd, agent_id, agent_name)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (chat_id, thread_id) DO UPDATE SET
                         agent_id = excluded.agent_id,
                         agent_name = coalesce(excluded.agent_name, agent_name);''',
                    (chat_id, thread_id, cwd, agent_id, agent_name),
                )
        except IntegrityError:
            return False
        return True

    def set_ai_agent_name(self, chat_id: int, thread_id: int, agent_name: str | None):
        with self.conn:
            self.conn.execute(
                'UPDATE AiSession SET agent_name = ? WHERE chat_id = ? AND thread_id = ?;',
                (agent_name, chat_id, thread_id),
            )

    def ai_isolated(self, chat_id: int, thread_id: int) -> bool:
        '''Whether `/isolate` isolated the agent of the topic.'''
        row = self.conn.execute(
            'SELECT isolated FROM AiSession WHERE chat_id = ? AND thread_id = ?;',
            (chat_id, thread_id),
        ).fetchone()
        return row is not None and bool(row[0])

    def toggle_ai_isolated(self, chat_id: int, thread_id: int, cwd: str) -> bool:
        '''Whether the agent of the topic is isolated after the toggle, where a
        topic without a session gets one that runs in `cwd`.'''
        with self.conn:
            return bool(
                self.conn.execute(
                    '''INSERT INTO AiSession (chat_id, thread_id, cwd, isolated)
                       VALUES (?, ?, ?, 1)
                       ON CONFLICT (chat_id, thread_id) DO UPDATE SET isolated = NOT isolated
                       RETURNING isolated;''',
                    (chat_id, thread_id, cwd),
                ).fetchone()[0]
            )

    def copy_ai_isolated(self, chat_id: int, source: int, target: int):
        '''Isolates the agent of the topic `target` when that of `source` is.'''
        with self.conn:
            self.conn.execute(
                '''UPDATE AiSession SET isolated = (
                     SELECT isolated FROM AiSession WHERE chat_id = ?1 AND thread_id = ?2
                   )
                   WHERE chat_id = ?1 AND thread_id = ?3;''',
                (chat_id, source, target),
            )

    def ai_agents_waiting(self, chat_id: int) -> list[tuple[int, str | None, str]]:
        '''The topic, the session id and the directory of each session of the
        private chat `chat_id` that has a task, a message or a reaction that
        waits for its turn.'''
        return self.conn.execute(
            '''SELECT thread_id, session_id, cwd FROM AiSession
               WHERE chat_id = ? AND thread_id IN (
                 SELECT thread_id FROM AiTask
                 UNION SELECT thread_id FROM AiInbox
                 UNION SELECT thread_id FROM AiReaction
               )
               ORDER BY thread_id;''',
            (chat_id,),
        ).fetchall()

    def ai_idle_sessions(self) -> list[tuple[int, int, int, bool]]:
        '''The chat, the topic, the idle time and the guest flag of
        `set_ai_idle` of each session with an idle timer.'''
        return [
            (chat_id, thread_id, at, bool(guest))
            for chat_id, thread_id, at, guest in self.conn.execute(
                '''SELECT chat_id, thread_id, idle_at, idle_guest FROM AiSession
                   WHERE idle_at IS NOT NULL;'''
            )
        ]

    def clear_ai_session(self, chat_id: int, thread_id: int, cwd: str) -> bool:
        '''Ends the session, and leaves `cwd` for the next one. Returns whether a
        session ended.'''
        with self.conn:
            ended = self.conn.execute(
                '''SELECT 1 FROM AiSession
                   WHERE chat_id = ? AND thread_id = ? AND session_id IS NOT NULL;''',
                (chat_id, thread_id),
            ).fetchone()
            self.conn.execute(
                '''INSERT INTO AiSession (chat_id, thread_id, cwd) VALUES (?, ?, ?)
                   ON CONFLICT DO UPDATE SET
                     session_id = NULL, cwd = excluded.cwd, last_message_id = NULL,
                     idle_at = NULL, idle_guest = NULL;''',
                (chat_id, thread_id, cwd),
            )
            return ended is not None

    def delete_ai_session(self, chat_id: int, thread_id: int):
        with self.conn:
            self.conn.execute(
                'DELETE FROM AiSession WHERE chat_id = ? AND thread_id = ?;', (chat_id, thread_id)
            )

    def has_ai_grant(self, thread_id: int, chat_id: int, topic_id: int) -> bool:
        '''Whether the session of the topic `thread_id` may use the topic of the
        chat, where a grant of topic 0 covers the whole chat.'''
        cursor = self.conn.execute(
            '''SELECT 1 FROM AiGrant
               WHERE thread_id = ? AND chat_id = ? AND topic_id IN (0, ?);''',
            (thread_id, chat_id, topic_id),
        )
        return cursor.fetchone() is not None

    def add_ai_grant(self, thread_id: int, chat_id: int, topic_id: int) -> int:
        with self.conn:
            r = self.conn.execute(
                '''INSERT INTO AiGrant (thread_id, chat_id, topic_id) VALUES (?, ?, ?)
                   ON CONFLICT DO UPDATE SET id = id RETURNING id;''',
                (thread_id, chat_id, topic_id),
            )
            return r.fetchone()[0]

    def ai_grants(self) -> list[tuple[int, int, int, int]]:
        '''The id, the topic of the session, the chat and the topic of the chat
        of each grant, by the topic of the session.'''
        return self.conn.execute(
            'SELECT id, thread_id, chat_id, topic_id FROM AiGrant ORDER BY thread_id, id;'
        ).fetchall()

    def copy_ai_grants(self, source: int, thread_id: int):
        with self.conn:
            self.conn.execute(
                '''INSERT INTO AiGrant (thread_id, chat_id, topic_id)
                   SELECT ?, chat_id, topic_id FROM AiGrant WHERE thread_id = ?;''',
                (thread_id, source),
            )

    def delete_ai_grants(self, thread_id: int):
        with self.conn:
            self.conn.execute('DELETE FROM AiGrant WHERE thread_id = ?;', (thread_id,))

    def delete_ai_grant(self, id: int):
        with self.conn:
            self.conn.execute('DELETE FROM AiGrant WHERE id = ?;', (id,))

    def is_ai_chat(self, chat_id: int, thread_id: int) -> bool:
        cursor = self.conn.execute(
            'SELECT 1 FROM AiChat WHERE chat_id = ? AND thread_id = ?;', (chat_id, thread_id)
        )
        return cursor.fetchone() is not None

    def add_ai_chat(self, chat_id: int, thread_id: int):
        with self.conn:
            self.conn.execute(
                'INSERT OR IGNORE INTO AiChat (chat_id, thread_id) VALUES (?, ?);',
                (chat_id, thread_id),
            )

    def toggle_ai_chat(self, chat_id: int, thread_id: int) -> bool:
        '''Whether the chat is an AI chat after the toggle.'''
        with self.conn:
            r = self.conn.execute(
                'DELETE FROM AiChat WHERE chat_id = ? AND thread_id = ?;', (chat_id, thread_id)
            )
            if r.rowcount:
                return False
            self.conn.execute(
                'INSERT INTO AiChat (chat_id, thread_id) VALUES (?, ?);', (chat_id, thread_id)
            )
        return True

    def ai_since(self, chat_id: int) -> int | None:
        '''The earliest message of the chat that its sessions read from Telegram,
        or None when they read all of it.'''
        row = self.conn.execute(
            'SELECT message_id FROM AiSince WHERE chat_id = ?;', (chat_id,)
        ).fetchone()
        return None if row is None else row[0]

    def set_ai_since(self, chat_id: int, message_id: int | None):
        with self.conn:
            if message_id is None:
                self.conn.execute('DELETE FROM AiSince WHERE chat_id = ?;', (chat_id,))
            else:
                self.conn.execute(
                    'INSERT OR REPLACE INTO AiSince (chat_id, message_id) VALUES (?, ?);',
                    (chat_id, message_id),
                )

    def hide_ai_message(self, chat_id: int, message_id: int):
        '''Keeps the message out of what the sessions of the chat read from
        Telegram.'''
        with self.conn:
            self.conn.execute(
                'INSERT OR IGNORE INTO AiHidden (chat_id, message_id) VALUES (?, ?);',
                (chat_id, message_id),
            )

    def ai_hidden(self, chat_id: int) -> frozenset[int]:
        cursor = self.conn.execute('SELECT message_id FROM AiHidden WHERE chat_id = ?;', (chat_id,))
        return frozenset(id for (id,) in cursor)

    def ai_sticker_packs(self) -> list[str]:
        return [
            row[0] for row in self.conn.execute('SELECT name FROM AiStickerPack ORDER BY rowid;')
        ]

    def add_ai_sticker_pack(self, name: str) -> bool:
        with self.conn:
            r = self.conn.execute('INSERT OR IGNORE INTO AiStickerPack (name) VALUES (?);', (name,))
            return r.rowcount > 0

    def delete_ai_sticker_pack(self, name: str) -> bool:
        with self.conn:
            r = self.conn.execute('DELETE FROM AiStickerPack WHERE name = ?;', (name,))
            return r.rowcount > 0

    def set_ai_sticker_note(
        self, file_unique_id: str, pack: str, agent: int | None, at: int, note: str
    ):
        '''Writes the note of `agent` on the sticker in place of its earlier one.'''
        with self.conn:
            self.conn.execute(
                'INSERT OR REPLACE INTO AiStickerNote (file_unique_id, pack, agent, at, note) '
                'VALUES (?, ?, ?, ?, ?);',
                (file_unique_id, pack, agent, at, note),
            )

    def delete_ai_sticker_note(self, file_unique_id: str, agent: int | None) -> bool:
        with self.conn:
            return (
                self.conn.execute(
                    'DELETE FROM AiStickerNote WHERE file_unique_id = ? AND agent IS ?;',
                    (file_unique_id, agent),
                ).rowcount
                > 0
            )

    def ai_sticker_notes(self, query: str) -> list[tuple[str, str, int | None, int | None, str]]:
        '''The file unique id, the pack, the agent, the time and the text of each
        note that holds `query`, in any case of ASCII letters.'''
        return self.conn.execute(
            'SELECT file_unique_id, pack, agent, at, note FROM AiStickerNote '
            'WHERE instr(lower(note), lower(?)) ORDER BY rowid;',
            (query,),
        ).fetchall()

    def ai_sticker_notes_of(
        self, file_unique_ids: Iterable[str]
    ) -> dict[str, list[tuple[int | None, int | None, str]]]:
        '''The agent, the time and the text of each note on each sticker of
        `file_unique_ids` that has one.'''
        notes: dict[str, list[tuple[int | None, int | None, str]]] = {}
        for unique_id, agent, at, note in self.conn.execute(
            'SELECT file_unique_id, agent, at, note FROM AiStickerNote '
            'WHERE file_unique_id IN (SELECT value FROM json_each(?)) ORDER BY rowid;',
            (json.dumps(list(file_unique_ids)),),
        ):
            notes.setdefault(unique_id, []).append((agent, at, note))
        return notes

    def add_ai_task(
        self, thread_id: int, at: int, note: str, *, unattended: bool, ephemeral: bool
    ) -> int:
        with self.conn:
            r = self.conn.execute(
                'INSERT INTO AiTask (thread_id, at, note, unattended, ephemeral) '
                'VALUES (?, ?, ?, ?, ?) RETURNING id;',
                (thread_id, at, note, unattended, ephemeral),
            )
            return r.fetchone()[0]

    def ai_tasks(self, thread_id: int | None = None) -> list[tuple[int, int, int, str, bool, bool]]:
        '''The id, topic, time, note, whether an unattended turn set it, and
        whether its turn is ephemeral, of each task of the topic `thread_id`, or
        of every topic without it, earliest first.'''
        return [
            (id, thread, at, note, bool(unattended), bool(ephemeral))
            for id, thread, at, note, unattended, ephemeral in self.conn.execute(
                'SELECT id, thread_id, at, note, unattended, ephemeral FROM AiTask '
                'WHERE ?1 IS NULL OR thread_id = ?1 ORDER BY at, id;',
                (thread_id,),
            )
        ]

    def delete_ai_task(self, id: int, thread_id: int) -> bool:
        with self.conn:
            r = self.conn.execute(
                'DELETE FROM AiTask WHERE id = ? AND thread_id = ?;', (id, thread_id)
            )
            return r.rowcount > 0

    def add_ai_inbox(self, thread_id: int, messages: Iterable[int]):
        with self.conn:
            self.conn.executemany(
                'INSERT OR IGNORE INTO AiInbox (thread_id, message) VALUES (?, ?);',
                ((thread_id, m) for m in messages),
            )

    def ai_inbox(self, thread_id: int) -> list[tuple[int, int | None]]:
        '''The id of each message that waits for a turn of the agent of the topic
        `thread_id`, oldest first, with the channel that the message lies in.'''
        return self.conn.execute(
            '''SELECT i.message, c.id FROM AiInbox i
               JOIN Message m ON m.id = i.message
               LEFT JOIN AiChannel c ON c.chat_id = m.chat_id AND c.thread_id = m.thread_id
               WHERE i.thread_id = ? ORDER BY i.message;''',
            (thread_id,),
        ).fetchall()

    def ai_channel_inbox(self, channel: int) -> list[tuple[int, int]]:
        '''The topic of each agent that a message of the channel waits for, with
        the id of the message.'''
        return self.conn.execute(
            '''SELECT i.thread_id, i.message FROM AiInbox i
               JOIN Message m ON m.id = i.message
               JOIN AiChannel c ON c.chat_id = m.chat_id AND c.thread_id = m.thread_id
               WHERE c.id = ?;''',
            (channel,),
        ).fetchall()

    def ai_owed_channels(self, thread_id: int) -> list[int]:
        '''Each channel whose message waits for the agent of the topic.'''
        return [
            channel
            for (channel,) in self.conn.execute(
                '''SELECT DISTINCT c.id FROM AiInbox i
                   JOIN Message m ON m.id = i.message
                   JOIN AiChannel c ON c.chat_id = m.chat_id AND c.thread_id = m.thread_id
                   WHERE i.thread_id = ? ORDER BY c.id;''',
                (thread_id,),
            )
        ]

    def ai_channel_at(self, channel: int) -> tuple[int, int] | None:
        '''The chat and the topic of the channel.'''
        return self.conn.execute(
            'SELECT chat_id, thread_id FROM AiChannel WHERE id = ?;', (channel,)
        ).fetchone()

    def delete_ai_inbox(self, thread_id: int, messages: Iterable[int]):
        with self.conn:
            self.conn.executemany(
                'DELETE FROM AiInbox WHERE thread_id = ? AND message = ?;',
                ((thread_id, m) for m in messages),
            )

    def add_ai_reaction(
        self,
        thread_id: int,
        emoji: str,
        to: int | str,
        by: int | tuple[int, str] | None,
    ):
        '''Adds a reaction with `emoji` for the agent of the topic `thread_id` to
        the recorded message `to`, or to the text `to`, by the agent of the
        topic `by`, by an agent of another bot as its bot and its id, or by
        `USER_ID` for None.'''
        message, text = (to, None) if isinstance(to, int) else (None, to)
        match by:
            case int():
                by_thread, by_bot, by_agent = by, None, None
            case (bot, agent):
                by_thread, by_bot, by_agent = None, bot, agent
            case None:
                by_thread = by_bot = by_agent = None
        with self.conn:
            self.conn.execute(
                'INSERT INTO AiReaction '
                '(thread_id, at, emoji, message, text, by_thread, by_bot, by_agent) '
                'VALUES (?, unixepoch(), ?, ?, ?, ?, ?, ?);',
                (thread_id, emoji, message, text, by_thread, by_bot, by_agent),
            )

    def ai_reactions(
        self, thread_id: int
    ) -> list[tuple[int, int, str, int | str, int | tuple[int, str] | None]]:
        '''The id, the time, the emoji, the message or the text and the sender
        of each reaction for the agent of the topic `thread_id`, as
        `add_ai_reaction` takes them, oldest first.'''
        rows = self.conn.execute(
            'SELECT id, at, emoji, message, text, by_thread, by_bot, by_agent FROM AiReaction '
            'WHERE thread_id = ? ORDER BY id;',
            (thread_id,),
        )
        return [
            (
                id,
                at,
                emoji,
                text if message is None else message,
                by_thread if by_bot is None else (by_bot, by_agent),
            )
            for id, at, emoji, message, text, by_thread, by_bot, by_agent in rows
        ]

    def delete_ai_reaction(self, id: int):
        with self.conn:
            self.conn.execute('DELETE FROM AiReaction WHERE id = ?;', (id,))

    def save_message(self, chat_id: int, message_id: int, thread_id: int, data: str):
        '''Records a message, which keeps its `id` through an edit.'''
        # An upsert would take an `id` from the sequence even for an edit.
        with self.conn:
            r = self.conn.execute(
                'UPDATE Message SET thread_id = ?, data = ? WHERE chat_id = ? AND message_id = ?;',
                (thread_id, data, chat_id, message_id),
            )
            if not r.rowcount:
                self.conn.execute(
                    'INSERT INTO Message (chat_id, message_id, thread_id, data) '
                    'VALUES (?, ?, ?, ?);',
                    (chat_id, message_id, thread_id, data),
                )

    def delete_message(self, chat_id: int, message_id: int):
        if (row := self.message_at(chat_id, message_id)) is not None:
            self.delete_messages((row[0],))

    def delete_messages(self, ids: Iterable[int]):
        '''Deletes the recorded messages `ids` with the `AiWidget` rows of their
        widgets, and their rows of `AiInbox` and `AiReaction`, whose turns would
        show them by an id that names no message.'''
        with self.conn:
            for id in ids:
                self.conn.execute('DELETE FROM AiInbox WHERE message = ?;', (id,))
                self.conn.execute('DELETE FROM AiReaction WHERE message = ?;', (id,))
                cursor = self.conn.execute(
                    'DELETE FROM Message WHERE id = ? RETURNING chat_id, message_id;', (id,)
                )
                if (row := cursor.fetchone()) is not None:
                    self.conn.execute(
                        'DELETE FROM AiWidget WHERE chat_id = ? AND message_id = ?;', row
                    )

    def add_ai_widget(self, chat_id: int, message_id: int, on_request: str):
        with self.conn:
            self.conn.execute(
                'INSERT INTO AiWidget (chat_id, message_id, on_request) VALUES (?, ?, ?);',
                (chat_id, message_id, on_request),
            )

    def ai_widget(self, chat_id: int, message_id: int) -> str | None:
        '''The `on_request` of the widget of a message.'''
        cursor = self.conn.execute(
            'SELECT on_request FROM AiWidget WHERE chat_id = ? AND message_id = ?;',
            (chat_id, message_id),
        )
        return row[0] if (row := cursor.fetchone()) else None

    def add_ai_answer(self, chat_id: int, message_id: int, api_id: str):
        '''Records the chat message that holds a text of the message `api_id`
        of Claude, where the message of a guest answer holds every text of its
        turn and keeps the latest one.'''
        with self.conn:
            self.conn.execute(
                '''INSERT INTO AiAnswer (chat_id, message_id, api_id) VALUES (?, ?, ?)
                   ON CONFLICT(chat_id, message_id) DO UPDATE SET api_id = excluded.api_id;''',
                (chat_id, message_id, api_id),
            )

    def ai_answer(self, chat_id: int, message_id: int) -> str | None:
        '''The message of Claude that a chat message is an answer of.'''
        cursor = self.conn.execute(
            'SELECT api_id FROM AiAnswer WHERE chat_id = ? AND message_id = ?;',
            (chat_id, message_id),
        )
        return row[0] if (row := cursor.fetchone()) else None

    def ai_answers(
        self, chat_id: int, api_ids: Iterable[str], *, recorded: bool
    ) -> list[tuple[int, str]]:
        '''The id of each chat message that is an answer of one of the messages
        `api_ids` of Claude, with that message, where the `id` of the record
        stands for the message of a `recorded` chat.'''
        return self.conn.execute(
            '''SELECT m.id, a.api_id FROM AiAnswer a JOIN Message m USING (chat_id, message_id)
               WHERE a.chat_id = ? AND a.api_id IN (SELECT value FROM json_each(?));'''
            if recorded
            else '''SELECT message_id, api_id FROM AiAnswer
               WHERE chat_id = ? AND api_id IN (SELECT value FROM json_each(?));''',
            (chat_id, json.dumps(list(api_ids))),
        ).fetchall()

    def set_ai_page(self, id: str, thread_id: int, path: str, on_request: str | None) -> str:
        '''Gives the page of the file `path` to the agent of the topic
        `thread_id` with its `on_request`, and returns the id of the page, which
        is `id` for a new page.'''
        with self.conn:
            cursor = self.conn.execute(
                '''INSERT INTO AiPage (id, thread_id, path, on_request) VALUES (?, ?, ?, ?)
                   ON CONFLICT(path) DO UPDATE
                   SET thread_id = excluded.thread_id, on_request = excluded.on_request
                   RETURNING id;''',
                (id, thread_id, path, on_request),
            )
            return cursor.fetchone()[0]

    def ai_page(self, id: str) -> tuple[int, str, str | None] | None:
        '''The topic, the file and the `on_request` of a page.'''
        cursor = self.conn.execute(
            'SELECT thread_id, path, on_request FROM AiPage WHERE id = ?;', (id,)
        )
        return cursor.fetchone()

    def ai_channel(self, chat_id: int, thread_id: int) -> int | None:
        '''The id of the channel of the topic.'''
        cursor = self.conn.execute(
            'SELECT id FROM AiChannel WHERE chat_id = ? AND thread_id = ?;', (chat_id, thread_id)
        )
        return None if (row := cursor.fetchone()) is None else row[0]

    def get_ai_channel_id(self, channel: int) -> str | None:
        cursor = self.conn.execute('SELECT channel_id FROM AiChannel WHERE id = ?;', (channel,))
        return None if (row := cursor.fetchone()) is None else row[0]

    def set_ai_channel_id(self, channel: int, channel_id: str) -> bool:
        '''Gives the channel the channel id. Returns whether no other channel
        has it.'''
        with self.conn:
            r = self.conn.execute(
                'UPDATE OR IGNORE AiChannel SET channel_id = ? WHERE id = ?;', (channel_id, channel)
            )
        return r.rowcount > 0

    def ai_discussion(self, channel: int) -> bool:
        cursor = self.conn.execute('SELECT discussion FROM AiChannel WHERE id = ?;', (channel,))
        return (row := cursor.fetchone()) is not None and bool(row[0])

    def toggle_ai_discussion(self, chat_id: int, thread_id: int) -> tuple[int, bool] | None:
        '''The id of the channel of the topic and whether discussion is on there
        after the toggle, or None when the topic is no channel.'''
        with self.conn:
            cursor = self.conn.execute(
                '''UPDATE AiChannel SET discussion = NOT discussion
                   WHERE chat_id = ? AND thread_id = ? RETURNING id, discussion;''',
                (chat_id, thread_id),
            )
            return None if (row := cursor.fetchone()) is None else (row[0], bool(row[1]))

    def ai_channel_members(self, channel: int) -> list[int]:
        cursor = self.conn.execute(
            'SELECT agent FROM AiMember WHERE channel = ? ORDER BY agent;', (channel,)
        )
        return [agent for (agent,) in cursor]

    def ai_channels_of(self, agent: int) -> list[tuple[int, int, int]]:
        '''The id, the chat and the topic of each channel of the agent.'''
        cursor = self.conn.execute(
            '''SELECT c.id, c.chat_id, c.thread_id
               FROM AiMember m JOIN AiChannel c ON c.id = m.channel
               WHERE m.agent = ? ORDER BY c.id;''',
            (agent,),
        )
        return cursor.fetchall()

    def join_ai_channel(self, chat_id: int, thread_id: int, agent: int) -> tuple[int, bool]:
        '''Adds the agent to the channel of the topic, which the topic becomes
        unless it is one already. Returns the id of the channel and whether the
        agent was no member.'''
        with self.conn:
            # An insert that the unique key ignores would take an `id` too.
            if (channel := self.ai_channel(chat_id, thread_id)) is None:
                (channel,) = self.conn.execute(
                    'INSERT INTO AiChannel (chat_id, thread_id) VALUES (?, ?) RETURNING id;',
                    (chat_id, thread_id),
                ).fetchone()
            r = self.conn.execute(
                'INSERT OR IGNORE INTO AiMember (channel, agent) VALUES (?, ?);', (channel, agent)
            )
            return channel, r.rowcount > 0

    def leave_ai_channel(self, chat_id: int, thread_id: int, agent: int) -> int | None:
        '''Removes the agent from the channel of the topic, with the messages of
        the channel that wait for its turn. Returns the id of the channel, or
        None when the agent was no member.'''
        if (channel := self.ai_channel(chat_id, thread_id)) is None:
            return None
        with self.conn:
            r = self.conn.execute(
                'DELETE FROM AiMember WHERE channel = ? AND agent = ?;', (channel, agent)
            )
            self.conn.execute(
                '''DELETE FROM AiInbox WHERE thread_id = ? AND message IN (
                     SELECT id FROM Message WHERE chat_id = ? AND thread_id = ?
                   );''',
                (agent, chat_id, thread_id),
            )
        return channel if r.rowcount else None

    def messages_from(self, chat_id: int, thread_id: int, first: int) -> list[tuple[int, str]]:
        '''The `id` and the data of each message of the topic from the message
        `first` on.'''
        cursor = self.conn.execute(
            '''SELECT id, data FROM Message
               WHERE chat_id = ? AND thread_id = ? AND id >= ? ORDER BY id;''',
            (chat_id, thread_id, first),
        )
        return cursor.fetchall()

    def get_message(self, id: int) -> str | None:
        cursor = self.conn.execute('SELECT data FROM Message WHERE id = ?;', (id,))
        return row[0] if (row := cursor.fetchone()) else None

    def message_at(self, chat_id: int, message_id: int) -> tuple[int, str] | None:
        '''The `id` and the data of the message `message_id` of the chat.'''
        cursor = self.conn.execute(
            'SELECT id, data FROM Message WHERE chat_id = ? AND message_id = ?;',
            (chat_id, message_id),
        )
        return cursor.fetchone()

    def last_message_id(self) -> int | None:
        return self.conn.execute('SELECT max(id) FROM Message;').fetchone()[0]

    def find_messages(
        self,
        places: Collection[tuple[int, int]],
        *,
        after: int = 0,
        before: int | None = None,
        limit: int,
        query: str | None = None,
        sender_id: int | None = None,
    ) -> list[tuple[int, str]]:
        '''The `id` and the data of each of the latest `limit` messages of the
        topics `places`, each a chat and a topic, between the two ids, whose
        text, caption or rich message contains `query`, ignoring the case of
        ASCII letters, and whose sender is `sender_id`, newest first.'''
        cursor = self.conn.execute(
            '''SELECT id, data FROM Message
               WHERE (chat_id, thread_id) IN
                   (SELECT value ->> 0, value ->> 1 FROM json_each(:places))
               AND id > :after
               AND (:before IS NULL OR id < :before)
               AND (:query IS NULL OR instr(
                   lower(coalesce(
                       data ->> '$.text',
                       data ->> '$.caption',
                       rich_text(data -> '$.rich_message'),
                       ''
                   )),
                   lower(:query)
               ))
               AND (:sender IS NULL OR data ->> '$.from.id' = :sender)
               ORDER BY id DESC LIMIT :limit;''',
            {
                'places': json.dumps(list(places)),
                'after': after,
                'before': before,
                'query': query,
                'sender': sender_id,
                'limit': limit,
            },
        )
        return cursor.fetchall()
