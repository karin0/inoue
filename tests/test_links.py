import pytest

from inoue.links import restore_url


@pytest.mark.parametrize(
    ('word', 'url'),
    [
        ('dQw4w9WgXcQ', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'),
        ('av12345', 'https://www.bilibili.com/video/av12345'),
        ('AV12345', 'https://www.bilibili.com/video/av12345'),
        ('BV1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        ('bv1GJ411x7h7', 'https://www.bilibili.com/video/BV1GJ411x7h7'),
        ('information', None),
        ('PROGRAMMING', None),
        ('av1', None),
        ('av1234', None),
    ],
)
def test_a_bare_id_is_told_apart_from_a_word(word: str, url: str | None):
    assert restore_url(word) == url
