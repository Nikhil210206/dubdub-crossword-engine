"""The `fetch` command: builds each day's articles from the archive and saves them.

It reads the same-sized slice of every file for the day, then another, until each topic has
enough articles. Headlines are never printed, so nobody can tune anything on the final days.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial

import httpx

from crossword.config import NEWS_CACHE_DIR
from crossword.news.commoncrawl import NewsError, files_for, listing_for, read_slice
from crossword.news.corpus import DayNews, day_path, load_day, save_day
from crossword.news.extract import Story, extract
from crossword.news.select import choose_articles, missing

SLICE_BYTES = 24 * 1024 * 1024
MAX_ROUNDS = 6  # about 1.2 GB for one day
DOWNLOADS = 4  # at once, to be polite to a free service


def parse_dates(text: str) -> list[date]:
    """Accepts 2026-12-18..2026-12-21, or days separated by commas, or a mix."""
    days: set[date] = set()
    for part in text.split(","):
        first, _, last = part.strip().partition("..")
        try:
            start, end = date.fromisoformat(first), date.fromisoformat(last or first)
        except ValueError:
            raise NewsError(f"{part.strip()!r} is not a date like 2026-12-18 or a range like 2026-12-18..2026-12-21") from None
        if end < start:
            raise NewsError(f"{part.strip()!r} ends before it starts")
        days.update(start + timedelta(days=n) for n in range((end - start).days + 1))
    return sorted(days)


def build_day(day: date, http: httpx.Client, pool: Executor, echo: Callable[[str], None]) -> DayNews:
    files = files_for(day, listing_for(day, http))
    offsets = dict.fromkeys(files, 0)  # a file leaves this once it has been read to the end
    stories: list[Story] = []
    for turn in range(1, MAX_ROUNDS + 1):
        read = partial(_read, offsets=dict(offsets), http=http)
        # map() keeps the files in order, so the result never depends on which download finishes first.
        for path, part in zip(list(offsets), pool.map(read, list(offsets)), strict=True):
            stories += filter(None, map(extract, part.pages))
            offsets[path] = part.next_offset
            if part.at_end:
                del offsets[path]
        last = turn == MAX_ROUNDS or not offsets
        # Variety between outlets is worth more downloading, but not a day without enough articles.
        articles = choose_articles(day, stories, None) if last else choose_articles(day, stories)
        short = missing(articles)
        echo(f"{day}: read part {turn} of {len(files)} files, {_counts(articles)}")
        if not short:
            return DayNews(news_date=day.isoformat(), articles=articles)
        if last:
            break
    raise NewsError(f"{day} is short of articles: " + ", ".join(f"{n} more {topic}" for topic, n in short.items()))


def _read(path: str, offsets: dict[str, int], http: httpx.Client):
    return read_slice(path, offsets[path], SLICE_BYTES, http, NEWS_CACHE_DIR)


def _counts(articles: Sequence) -> str:
    return ", ".join(f"{n} {topic}" for topic, n in Counter(a.topic for a in articles).items()) or "no articles"


def fetch_days(days: Sequence[date], force: bool, echo: Callable[[str], None]) -> bool:
    """Saves every day it can. Returns False if any day failed."""
    all_good = True
    timeout = httpx.Timeout(60)
    with httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=DOWNLOADS)) as http, ThreadPoolExecutor(DOWNLOADS) as pool:
        for day in days:
            try:
                if day_path(day).exists() and not force:
                    echo(f"{day}: already saved, {_counts(load_day(day_path(day)).articles)}")
                    continue
                news = build_day(day, http, pool, echo)
            except NewsError as exc:
                echo(f"{day}: FAILED. {exc}")
                all_good = False
                continue
            save_day(news)
            echo(f"{day}: saved {len(news.articles)} articles from {len({a.source for a in news.articles})} outlets")
    return all_good
