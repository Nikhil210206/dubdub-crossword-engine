"""Reads Common Crawl's news archive (CC-NEWS). Free, with no account or key.

The archive is a series of 1 GB files, each holding about three hours of crawled pages from
all over the world. A file is many small gzip blocks in a row, one page each. We read a file
in slices, keep only pages from the outlets we know, and remember where the last whole block
ended so the next slice can start there. Files never change once published, so the same
slices always give the same pages.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
import time
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from pathlib import Path

import httpx

from crossword.config import NEWS_TZ
from crossword.news.outlets import OUTLETS, outlet_for

BASE_URL = "https://data.commoncrawl.org/"
ATTEMPTS = 4


class NewsError(RuntimeError):
    """The news for a day could not be fetched or is not good enough."""


@dataclass(frozen=True)
class Page:
    url: str
    html: str


@dataclass(frozen=True)
class Slice:
    pages: list[Page]
    next_offset: int
    at_end: bool


# --- Which files hold a day's news ---


def file_start(path: str) -> datetime:
    """crawl-data/CC-NEWS/2026/12/CC-NEWS-20261218063353-00042.warc.gz -> 2026-12-18 06:33:53 UTC."""
    return datetime.strptime(re.search(r"CC-NEWS-(\d{14})-", path)[1], "%Y%m%d%H%M%S").replace(tzinfo=UTC)


def files_for(day: date, listing: Iterable[str]) -> list[str]:
    """Files whose crawl started during the IST day, from 5:30 am (midnight UTC) to midnight.

    A day only counts as finished once a later file is listed, so a day never
    changes between one fetch and the next.
    """
    end = datetime.combine(day + timedelta(days=1), clock(0), NEWS_TZ)
    start = datetime.combine(day, clock(0), UTC)
    paths = sorted(set(listing), key=file_start)
    if not paths or file_start(paths[-1]) < end:
        raise NewsError(f"{day} is not fully archived yet. Common Crawl usually catches up by about 8 am IST the next day")
    chosen = [p for p in paths if start <= file_start(p) < end]
    if not chosen:
        raise NewsError(f"the archive has no files for {day}")
    return chosen


def listing_for(day: date, http: httpx.Client) -> list[str]:
    """Every archive file for the day's month, plus the next month's if the next day falls in it."""
    paths: list[str] = []
    for first in sorted({day.replace(day=1), (day + timedelta(days=1)).replace(day=1)}):
        url = f"{BASE_URL}crawl-data/CC-NEWS/{first:%Y/%m}/warc.paths.gz"
        reply = _retry(lambda url=url: http.get(url), url)
        if reply.status_code == 404:  # the month has not started yet
            continue
        paths += gzip.decompress(reply.content).decode().split()
    return paths


# --- Reading one slice ---


def blocks(chunks: Iterable[bytes]) -> Iterator[tuple[bytes, int]]:
    """Each whole gzip block, with its compressed size. A block cut off at the end is left out."""
    unzip = zlib.decompressobj(31)
    parts: list[bytes] = []
    size = 0
    for chunk in chunks:
        while chunk:
            parts.append(unzip.decompress(chunk))
            size += len(chunk) - len(unzip.unused_data)
            if not unzip.eof:
                break
            yield b"".join(parts), size
            chunk = unzip.unused_data
            unzip, parts, size = zlib.decompressobj(31), [], 0


def parse_page(block: bytes) -> Page | None:
    """A web page from a known outlet, or None for anything else."""
    if b"WARC-Type: response" not in block[:1000]:
        return None
    warc_head, _, http = block.partition(b"\r\n\r\n")
    found = re.search(rb"(?im)^WARC-Target-URI:\s*<?([^\s>]+)", warc_head)
    url = found[1].decode("utf-8", "replace") if found else ""
    if outlet_for(url) is None:
        return None
    http_head, _, body = http.partition(b"\r\n\r\n")
    if b" 200" not in http_head.split(b"\r\n", 1)[0]:
        return None
    return Page(url, _decode(http_head, body))


def _decode(http_head: bytes, body: bytes) -> str:
    found = re.search(rb"(?i)charset=[\"']?([\w-]+)", http_head) or re.search(rb"(?i)charset=[\"']?([\w-]+)", body[:3000])
    try:
        return body.decode(found[1].decode() if found else "utf-8", "replace")
    except LookupError:  # a charset Python has never heard of
        return body.decode("utf-8", "replace")


def read_slice(path: str, offset: int, length: int, http: httpx.Client, cache: Path | None = None) -> Slice:
    """Pages from known outlets in one stretch of a file. Saved, so an interrupted fetch can carry on."""
    saved = cache / f"{_slice_key(path, offset, length)}.json.gz" if cache else None
    if saved and saved.exists():
        raw = json.loads(gzip.decompress(saved.read_bytes()))
        return Slice([Page(**p) for p in raw["pages"]], raw["next_offset"], raw["at_end"])
    result = _retry(lambda: _download_slice(path, offset, length, http), path)
    if saved:
        raw = {"pages": [vars(p) for p in result.pages], "next_offset": result.next_offset, "at_end": result.at_end}
        write_atomically(saved, gzip.compress(json.dumps(raw).encode(), 5))
    return result


def _download_slice(path: str, offset: int, length: int, http: httpx.Client) -> Slice:
    pages: list[Page] = []
    position = offset
    with http.stream("GET", BASE_URL + path, headers={"Range": f"bytes={offset}-{offset + length - 1}"}) as reply:
        if reply.status_code != 206:
            raise _BadStatus(reply.status_code)
        total = int(reply.headers["content-range"].rsplit("/", 1)[1])
        for block, size in blocks(reply.iter_raw(1 << 16)):
            position += size
            page = parse_page(block)
            if page:
                pages.append(page)
    at_end = offset + length >= total
    if position == offset and not at_end:
        raise NewsError(f"{path}: no whole page in {length} bytes")
    return Slice(pages, position, at_end)


def _slice_key(path: str, offset: int, length: int) -> str:
    wanted = hashlib.sha256(json.dumps(sorted(OUTLETS)).encode()).hexdigest()[:8]
    return f"{Path(path).name.removesuffix('.warc.gz')}-{offset}-{length}-{wanted}"


def write_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    os.replace(tmp, path)


class _BadStatus(Exception):
    pass


def _retry(call, what: str):
    """Tries again after a dropped connection or a busy server. Each try starts from scratch."""
    for attempt in range(ATTEMPTS):
        try:
            reply = call()
            if isinstance(reply, httpx.Response) and reply.status_code not in (200, 404):
                raise _BadStatus(reply.status_code)
            return reply
        except (httpx.TransportError, _BadStatus, zlib.error) as exc:
            problem = f"HTTP {exc}" if isinstance(exc, _BadStatus) else type(exc).__name__
            if attempt < ATTEMPTS - 1:
                time.sleep(2 * 2**attempt)
    raise NewsError(f"could not read {what} after {ATTEMPTS} tries ({problem})")
