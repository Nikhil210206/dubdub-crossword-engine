"""Reading the news archive. No network: a fake server serves a tiny archive file."""

from __future__ import annotations

import gzip
from datetime import date

import httpx
import pytest

from crossword.news import commoncrawl as cc
from crossword.news.outlets import outlet_for

PATH = "crawl-data/CC-NEWS/2026/12/CC-NEWS-20261218063353-00042.warc.gz"


def record(url: str, body: str = "<p>hello</p>", kind: str = "response", status: str = "200 OK", charset="utf-8") -> bytes:
    http = f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset={charset}\r\n\r\n".encode() + body.encode(charset)
    return gzip.compress(f"WARC/1.0\r\nWARC-Type: {kind}\r\nWARC-Target-URI: {url}\r\n\r\n".encode() + http + b"\r\n\r\n")


def server(data: bytes, failures: int = 0):
    """Answers byte ranges like the real archive. Returns the client and the ranges it was asked for."""
    asked: list[tuple[int, int]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        first, last = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        asked.append((first, last))
        if len(asked) <= failures:
            return httpx.Response(503)
        part = data[first : last + 1]
        return httpx.Response(206, stream=httpx.ByteStream(part), headers={"content-range": f"bytes {first}-{last}/{len(data)}"})

    return httpx.Client(transport=httpx.MockTransport(handle)), asked


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(cc.time, "sleep", lambda _: None)


ARCHIVE = b"".join(record(f"https://www.goal.com/en/news/story-{i}", f"<p>story {i} {'x' * (40 * i)}</p>") for i in range(30))


def test_slices_join_up_without_losing_or_repeating_a_page():
    http, _ = server(ARCHIVE)
    offset, urls, at_end = 0, [], False
    while not at_end:
        part = cc.read_slice(PATH, offset, 700, http)
        urls += [p.url for p in part.pages]
        offset, at_end = part.next_offset, part.at_end
    assert urls == [f"https://www.goal.com/en/news/story-{i}" for i in range(30)]


def test_only_real_pages_from_known_outlets_are_kept():
    data = (
        record("https://www.goal.com/a")
        + record("https://www.goal.com/b", kind="request")
        + record("https://www.goal.com/c", status="404 Not Found")
        + record("https://spam.example.com/d")
        + record("https://notgoal.com/e")
    )
    assert [p.url for p in cc.read_slice(PATH, 0, 10_000, server(data)[0]).pages] == ["https://www.goal.com/a"]


def test_page_text_uses_the_charset_the_site_declares():
    data = record("https://variety.com/a", "<p>Beyoncé</p>", charset="iso-8859-1") + record("https://variety.com/b", "<p>Rosalía</p>")
    assert [p.html.strip() for p in cc.read_slice(PATH, 0, 10_000, server(data)[0]).pages] == ["<p>Beyoncé</p>", "<p>Rosalía</p>"]


def test_a_saved_slice_is_reused_without_the_network(tmp_path):
    http, asked = server(ARCHIVE)
    first = cc.read_slice(PATH, 0, 900, http, tmp_path)
    assert cc.read_slice(PATH, 0, 900, http, tmp_path) == first
    assert len(asked) == 1


def test_a_busy_server_is_retried_and_then_reported():
    http, asked = server(ARCHIVE, failures=2)
    assert cc.read_slice(PATH, 0, 900, http).pages and len(asked) == 3
    with pytest.raises(cc.NewsError, match="HTTP 503"):
        cc.read_slice(PATH, 0, 900, server(ARCHIVE, failures=99)[0])


def name(stamp: str) -> str:
    return f"crawl-data/CC-NEWS/{stamp[:4]}/{stamp[4:6]}/CC-NEWS-{stamp}-00001.warc.gz"


def test_a_day_uses_files_crawled_between_midnight_utc_and_midnight_ist():
    stamps = ["20261217235959", "20261218000000", "20261218182959", "20261218183000"]
    chosen = cc.files_for(date(2026, 12, 18), [name(s) for s in reversed(stamps)])
    assert chosen == [name("20261218000000"), name("20261218182959")]


def test_an_unfinished_day_is_refused():
    with pytest.raises(cc.NewsError, match="not fully archived"):
        cc.files_for(date(2027, 1, 2), [name("20270102010000"), name("20270102150000")])


def test_the_last_day_of_a_month_also_reads_the_next_month():
    def handle(request: httpx.Request) -> httpx.Response:
        stamp = {"2026/12": "20261231060000", "2027/01": "20270101014712"}.get(str(request.url).split("CC-NEWS/")[1][:7])
        return httpx.Response(200, content=gzip.compress(f"{name(stamp)}\n".encode())) if stamp else httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handle))
    day = date(2026, 12, 31)
    assert cc.files_for(day, cc.listing_for(day, http)) == [name("20261231060000")]


@pytest.mark.parametrize(
    "url, outlet",
    [
        ("https://timesofindia.indiatimes.com/sports/x", "The Times of India"),
        ("https://economictimes.indiatimes.com/news/x", "The Economic Times"),
        ("https://sportstar.thehindu.com/cricket/x", "Sportstar"),
        ("https://zeenews.india.com/x", "Zee News"),
        ("https://www.india.com/x", "India.com"),
        ("https://recipes.timesofindia.com/x", None),
        ("https://com/x", None),
        ("not a url", None),
    ],
)
def test_outlets_are_matched_by_their_full_domain(url, outlet):
    assert outlet_for(url) == outlet
