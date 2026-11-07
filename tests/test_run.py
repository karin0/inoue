import asyncio

from inoue.run import consumer


async def run_consumer(output: bytes) -> list[tuple[str, str | None]]:
    q: asyncio.Queue[bytes | None] = asyncio.Queue()
    q.put_nowait(output)
    q.put_nowait(None)
    sent: list[tuple[str, str | None]] = []

    async def send(content: tuple[str, str | None], _arg: None) -> None:
        sent.append(content)

    await consumer(q, send, None)
    return sent


async def test_a_marker_line_in_the_output_sends_its_file():
    sent = await run_consumer(b'done\nINOUE_SEND_FILE=out.mp4\n')
    assert ('out.mp4', 'file') in sent


async def test_the_marker_takes_no_instance_name():
    sent = await run_consumer(b'TESTBOT_SEND_FILE=out.mp4\n')
    assert all(mode != 'file' for _, mode in sent)
