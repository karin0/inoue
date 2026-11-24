import asyncio
import itertools
import json
import mmap
import os

from dataclasses import dataclass, field
from subprocess import DEVNULL, PIPE
from typing import TYPE_CHECKING

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot import (
    EditHandle,
    MessageArg,
    Responder,
    callback_query,
    command,
    disabled_button,
    escape,
    start,
    truncate_text,
)

from .env import MAX_TEXT_LENGTH
from .log import log
from .segments import Bold, Formatter, Link, Segment, Underline
from .text import pre_block_raw
from .utils import get_deep_link_url

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# >>> 2026-01-02 15:04:05 (1)
SECTION_SEP = b'>>> 202'
SECTION_SEP_OFFSET = 2
SECTION_GAP = 24

# One character takes up to 4 bytes in UTF-8.
SECTION_TEXT_LIMIT = MAX_TEXT_LENGTH << 2

# Max byte distance from viewport start to the match to ensure the match remains
# visible within MAX_TEXT_LENGTH limit. Subtract 400 bytes as headroom.
MAX_MATCH_LOOKBACK = MAX_TEXT_LENGTH - 400


@dataclass(frozen=True, slots=True, eq=False, match_args=False)
class Section:
    # True section boundaries driving navigation and edge detection.
    start: int
    end: int
    hit: bool

    # Boundaries of the rendered viewport.
    view_start: int
    view_end: int

    @staticmethod
    def discover(mm: mmap.mmap, off: int) -> Section | None:
        start = mm.rfind(SECTION_SEP, 0, off)
        # Search from off + 1 to avoid matching a separator starting exactly at off.
        end = mm.find(SECTION_SEP, off + 1)
        if end < 0:
            end = mm.size()

        # Render from start only if the match fits within MAX_TEXT_LENGTH;
        # otherwise, slide the viewport back to keep the match visible.
        if start >= 0 and off - start < MAX_MATCH_LOOKBACK:
            hit = True
            view_start = start + SECTION_SEP_OFFSET
        else:
            hit = False
            view_start = max(start, 0, off - MAX_MATCH_LOOKBACK)

        start = max(start, 0)
        view_end = min(end, view_start + SECTION_TEXT_LIMIT)
        log.info(
            'section: %d view %d-%d (hit=%s, section=%d-%d)',
            off,
            view_start,
            view_end,
            hit,
            start,
            end,
        )
        if view_start < view_end:
            return Section(start=start, end=end, hit=hit, view_start=view_start, view_end=view_end)

    def decode(self, mm: mmap.mmap) -> str:
        raw = mm[self.view_start : self.view_end]
        return raw.decode('utf-8', errors='replace').strip('�').strip()

    @property
    def next_offset(self) -> int:
        return max(0, self.start - SECTION_SEP_OFFSET - 1)

    @property
    def prev_offset(self) -> int:
        return self.end + SECTION_GAP


@dataclass(frozen=True, slots=True, eq=False, match_args=False)
class RGMatch:
    text: str
    line_number: int
    absolute_offset: int
    match: str
    # start: int
    # end: int

    def segment(self, i: int, j: int, k: int) -> Segment:
        # ruff: noqa: E741
        kw = self.match
        s = self.text

        p = s.index(kw)
        q = p + len(kw)
        l = p - 30
        r = q + 30

        if l > 0:
            pl = s[:l] if l <= 15 else s[:15] + '...'
        else:
            pl = ''
            r -= l
            l = 0

        pr = '' if r >= len(s) else '...'

        return (
            Link(
                [str(self.line_number) + ':' + pl + s[l:p], Underline(Bold(kw)), s[q:r] + pr],
                url=get_deep_link_url(f'rg_{i}_{j}_{k}'),
            ),
            '\n',
        )


@dataclass(frozen=True, slots=True, eq=False, match_args=False)
class RGFile:
    matches: list[RGMatch]
    path: str

    def render(
        self, fmt: Formatter, i: int, j: int, match_offset: int
    ) -> Iterable[tuple[int, int]]:
        if not fmt.try_append((Bold(self.path), '\n')):
            yield (j, match_offset)
            return
        for idx, m in enumerate(self.matches[match_offset:]):
            k = idx + match_offset
            yield (j, k)
            if not fmt.try_append(m.segment(i, j, k)):
                return


@dataclass(slots=True, eq=False, match_args=False)
class RGQuery:
    files: Sequence[RGFile]
    cwd: str
    match_cnt: int = 0
    page_num: int = 0
    page_offsets: list[tuple[int, int, int]] = field(default_factory=list)
    message: EditHandle | None = None

    def render(
        self, fmt: Formatter, i: int, file_offset: int, match_offset: int
    ) -> Iterable[tuple[int, int]]:
        assert file_offset >= 0
        assert match_offset >= 0
        assert file_offset < len(self.files)
        for idx, f in enumerate(self.files[file_offset:]):
            j = idx + file_offset
            mo = match_offset if idx == 0 else 0
            yield from f.render(fmt, i, j, mo)
            if fmt.full:
                return
        yield (-1, -1)


CWD = os.environ.get('RG_CWD')
QUERIES: list[RGQuery] = []
QUERY_LIMIT = 10
_query_idx = 0
MATCH_LIMIT = 500
RG_SECS = 30
PAGE_LIMIT = 10


def push_query(q: RGQuery):
    global _query_idx
    if len(QUERIES) >= QUERY_LIMIT:
        QUERIES[_query_idx] = q
        r = _query_idx
        _query_idx += 1
        if _query_idx >= QUERY_LIMIT:
            _query_idx = 0
    else:
        r = len(QUERIES)
        QUERIES.append(q)
    return r


@start('rg')
def handle_rg_start(rs: Responder, msg: Message, i: int, j: int, k: int):
    return asyncio.gather(msg.delete(), do_show(rs, i, j, k, None))


def do_show(rs: Responder, i: int, j: int, k: int | None, alt_off: int | None):
    query = QUERIES[i]
    message = query.message
    assert message is not None
    file = query.files[j]

    if alt_off is not None:
        off = alt_off
    else:
        assert k is not None
        off = file.matches[k].absolute_offset

    with (
        open(os.path.join(query.cwd, file.path), 'rb') as fp,
        mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm,
    ):
        if not (sect := Section.discover(mm, off)):
            return rs.reply_cached('Unable to show the section.')

        text = sect.decode(mm)
        file_size = mm.size()

    text = truncate_text(text)
    parse_mode = None
    if sect.hit and (p := text.find('\n')) >= 0:
        header = text[:p].strip()
        body = text[p + 1 :].strip()

        header = escape(header) + '\n'
        p = body.find('\n---\n')
        if p >= 0:  # Two-section body
            body1 = body[:p].strip()
            body2 = body[p + 5 :].strip()
            text = header + pre_block_raw(body1) + pre_block_raw(body2)
            parse_mode = 'MarkdownV2'
        else:
            text = header + pre_block_raw(body)
            parse_mode = 'MarkdownV2'

    prev_btn = (
        disabled_button(' ')
        if sect.end >= file_size
        else InlineKeyboardButton(text='Prev', callback_data=f'rg_show_{i}_{j}_{sect.prev_offset}')
    )
    next_btn = (
        disabled_button(' ')
        if sect.start <= 0
        else InlineKeyboardButton(text='Next', callback_data=f'rg_show_{i}_{j}_{sect.next_offset}')
    )

    row = [
        prev_btn,
        InlineKeyboardButton(text='Back', callback_data=f'rg_back_{i}'),
        next_btn,
    ]

    return message.edit_text(
        text, reply_markup=InlineKeyboardMarkup.from_row(row), parse_mode=parse_mode
    )


@callback_query('rg')
def handle_rg_callback(rs: Responder, cmd: str, idx: int, *args: int):
    list_pages = False
    match cmd:
        case 'back':
            query = QUERIES[idx]
            page_num = query.page_num
        case 'page':
            page_num = args[0]
            query = QUERIES[idx]
        case 'list':
            query = QUERIES[idx]
            page_num = query.page_num
            list_pages = True
        case 'show':
            j, off = args
            return do_show(rs, idx, j, None, off)
        case _:
            raise ValueError('bad rg callback: ' + cmd)

    text, markup = render_query_menu(query, idx, page_num=page_num, list_pages=list_pages)
    message = query.message
    assert message is not None
    return message.edit_text(text, parse_mode='HTML', reply_markup=markup)


async def _matches(stdout: asyncio.StreamReader) -> tuple[list[RGFile], int]:
    '''The files that rg reports on `stdout` with their matches, up to
    `MATCH_LIMIT` of them, and the number of the matches.'''
    files: list[RGFile] = []
    cnt = 0
    async for line in stdout:
        if line:
            line = json.loads(line)
            match line['type']:
                case 'begin':
                    files.append(RGFile(matches=[], path=line['data']['path']['text']))
                case 'match':
                    if not files:
                        continue
                    data = line['data']
                    match = data['submatches'][0]
                    files[-1].matches.append(
                        RGMatch(
                            text=data['lines']['text'].strip(),
                            line_number=data['line_number'],
                            absolute_offset=data['absolute_offset'],
                            match=match['match']['text'],
                            # start=match['start'],
                            # end=match['end'],
                        )
                    )
                    cnt += 1
                    if cnt >= MATCH_LIMIT:
                        break
    return files, cnt


async def _run_rg(arg: str, cwd: str) -> RGQuery:
    cmd = ('rg', '-Sm', str(MATCH_LIMIT), '--sortr', 'path', '--json', arg)
    child = await asyncio.create_subprocess_exec(
        *cmd, stdin=DEVNULL, stdout=PIPE, stderr=DEVNULL, cwd=cwd
    )
    assert child.stdout is not None
    try:
        async with asyncio.timeout(RG_SECS):
            files, cnt = await _matches(child.stdout)
            if cnt < MATCH_LIMIT and (r := await child.wait()):
                log.info('rg exited with code %d', r)
    finally:
        # rg still runs once the search has `MATCH_LIMIT` matches or `RG_SECS` pass.
        if child.returncode is None:
            child.kill()
            await child.wait()

    return RGQuery(files=files, cwd=cwd, match_cnt=cnt)


# `page_num` must be an existing or next page ( `<= len(page_offsets)`).
def render_page(query: RGQuery, idx: int, page_num: int = 0) -> str:
    offsets = (0, 0, 0) if page_num == 0 else query.page_offsets[page_num - 1]
    *render_offset, total_offset = offsets

    # Each yield precedes the try_append for that match. The last yielded
    # offset is therefore the first unrendered match (the resume point for
    # the next page), or (-1, -1) if all matches were rendered.
    #
    # This holds for all 3 cases of stopping: natural exhaustion (-1, -1),
    # formatter full, and `PAGE_LIMIT` exceeded (islice).
    #
    # Assuming `PAGE_LIMIT` and `MAX_TEXT_LENGTH` are reasonably large, we won't
    # end up with an empty page that blocks navigation, since the length of each
    # match is limited in `RGMatch.segment`. Therefore, the final `page_offset`
    # will always point to (-1, -1, cnt).
    fmt = Formatter(strict=True)
    rendered = list(itertools.islice(query.render(fmt, idx, *render_offset), PAGE_LIMIT + 1))
    assert rendered
    total = total_offset - 1 + len(rendered)
    offset = rendered[-1]
    result = fmt.html()

    page_offset = (offset[0], offset[1], total)
    if len(query.page_offsets) == page_num:
        log.info('rg: page %d for %d: %s', page_num, idx, page_offset)
        query.page_offsets.append(page_offset)
    else:
        assert query.page_offsets[page_num] == page_offset

    return result


def button(text: str, callback_data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text=text, callback_data=callback_data)


def render_query_menu(
    query: RGQuery, idx: int, page_num: int = 0, list_pages: bool = False
) -> tuple[str, InlineKeyboardMarkup | None]:
    if page_num >= len(query.page_offsets):
        while True:
            next_pn = len(query.page_offsets)
            fmt = render_page(query, idx, next_pn)
            off0, off1, total = query.page_offsets[next_pn]
            if off0 < 0 or page_num == next_pn:
                page_num = next_pn
                break
    else:
        fmt = render_page(query, idx, page_num)
        off0, off1, total = query.page_offsets[page_num]

    if off0 < 0:
        assert (off0, off1, total) == (-1, -1, query.match_cnt)
    else:
        assert off1 >= 0

    query.page_num = page_num

    if list_pages:
        row = []
        for pn, (_, _, off) in enumerate(query.page_offsets):
            text = '📄' if pn == page_num else f'{off} ({pn})'
            row.append(button(text, f'rg_page_{idx}_{pn}'))

        last_off = query.page_offsets[-1][2]
        last_pn = len(query.page_offsets) - 1
        if (left := query.match_cnt - last_off) > 0:
            # Not exhausted yet.
            guessed_max_page = last_pn + left // PAGE_LIMIT + 5
            row.extend(
                button(f'? ({pn})', f'rg_page_{idx}_{pn}')
                for pn in range(last_pn + 1, guessed_max_page)
            )

        # Group by 5 buttons per row.
        rows = tuple(row[i : i + 5] for i in range(0, len(row), 5))
        markup = InlineKeyboardMarkup(rows)
    elif total < query.match_cnt or page_num > 0:
        row = []
        if page_num > 0:
            row.append(button('Prev', f'rg_page_{idx}_{page_num - 1}'))
        else:
            row.append(disabled_button(' '))

        row.append(button(f'{total} / {query.match_cnt} ({page_num})', f'rg_list_{idx}'))

        if total < query.match_cnt:
            row.append(button('Next', f'rg_page_{idx}_{page_num + 1}'))
        else:
            row.append(disabled_button(' '))

        markup = InlineKeyboardMarkup.from_row(row)
    else:
        markup = None

    return fmt, markup


async def search(rs: Responder, keyword: str, suffix: str = '2'):
    '''Searches the files of `CWD` with `suffix` for `keyword`.'''
    if not keyword:
        return await rs.reply_cached('Provide a keyword.')

    query = await _run_rg(keyword, (CWD + suffix) if CWD else '.')

    if not query.files:
        return await rs.reply_cached('No matches.')

    idx = push_query(query)
    text, markup = render_query_menu(query, idx)
    query.message = await rs.reply_cached(text, parse_mode='HTML', reply_markup=markup)


@command
def handle_rg(rs: Responder, arg: MessageArg):
    '''Searches files in RG_CWD4'''
    return search(rs, arg, '4')


@command
def handle_rg0(rs: Responder, arg: MessageArg):
    '''Searches files in RG_CWD'''
    return search(rs, arg, '')


@command
def handle_rg2(rs: Responder, arg: MessageArg):
    '''Searches files in RG_CWD2'''
    return search(rs, arg, '2')


@command
def handle_rg4(rs: Responder, arg: MessageArg):
    '''Searches files in RG_CWD4'''
    return search(rs, arg, '4')
