"""Picks one day's articles from everything found in the archive. Same input, same pick."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import date

from crossword.config import ARTICLES_PER_TOPIC, MAX_ARTICLE_WORDS, MIN_ARTICLE_WORDS, NEWS_TZ, OTHER_ARTICLES, TOPICS
from crossword.models import Article, Topic
from crossword.news.extract import Story
from crossword.news.topics import topic_of
from crossword.text import fold_accents

WANTED: dict[Topic, int] = {t: OTHER_ARTICLES if t == "other" else ARTICLES_PER_TOPIC for t in TOPICS}
MAX_PER_OUTLET = 5  # for each topic, so that no topic is one site's view of the day
SAME_STORY = 0.6  # share of headline words in common


def usable_stories(day: date, stories: Iterable[Story]) -> dict[Topic, list[Story]]:
    """Stories published on that IST day, sorted by topic, without repeats or site boilerplate."""
    today = [s for s in stories if s.published.astimezone(NEWS_TZ).date() == day]
    today.sort(key=lambda s: (s.published, s.url))  # of two copies, the earliest one is kept
    sorted_out: dict[Topic, list[Story]] = {t: [] for t in TOPICS}
    for story in _without_boilerplate(_without_repeats(today)):
        topic = topic_of(story)
        if topic:
            sorted_out[topic].append(story)
    return sorted_out


def _headline_words(story: Story) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", fold_accents(story.title).lower()) if len(w) > 2)


def _without_repeats(stories: Sequence[Story]) -> list[Story]:
    """The same story on two pages, or on two outlets, counts once."""
    kept: list[tuple[frozenset[str], Story]] = []
    for story in stories:
        words = _headline_words(story)
        if not any(len(words & seen) >= SAME_STORY * len(words | seen) for seen, _ in kept):
            kept.append((words, story))
    return [story for _, story in kept]


def _without_boilerplate(stories: Sequence[Story]) -> list[Story]:
    """A sentence that appears in several of an outlet's stories belongs to the site, not to the news."""
    seen = Counter((s.outlet, line) for s in stories for line in s.sentences if len(line.split()) >= 5)
    cleaned = (replace(s, sentences=tuple(line for line in s.sentences if seen[s.outlet, line] < 2)) for s in stories)
    return [s for s in cleaned if sum(len(line.split()) for line in s.sentences) >= MIN_ARTICLE_WORDS]


def pick(stories: Sequence[Story], wanted: int, per_outlet: int | None = MAX_PER_OUTLET) -> list[Story]:
    """Takes turns between outlets. Inside an outlet the order is a hash of the address, which favours nothing."""
    turns: Counter[str] = Counter()
    queue = []
    for story in sorted(stories, key=lambda s: hashlib.sha256(s.url.encode()).hexdigest()):
        turns[story.outlet] += 1
        if per_outlet is None or turns[story.outlet] <= per_outlet:
            queue.append((turns[story.outlet], story.outlet, story))
    return [story for _, _, story in sorted(queue, key=lambda item: item[:2])[:wanted]]


def choose_articles(day: date, stories: Iterable[Story], per_outlet: int | None = MAX_PER_OUTLET) -> list[Article]:
    return [
        Article(
            id=f"{topic}-{number:02}",
            topic=topic,
            title=story.title,
            url=story.url,
            source=story.outlet,
            published_date=day.isoformat(),
            body=" ".join(" ".join(story.sentences).split()[:MAX_ARTICLE_WORDS]),
        )
        for topic, found in usable_stories(day, stories).items()
        for number, story in enumerate(pick(found, WANTED[topic], per_outlet), start=1)
    ]


def missing(articles: Sequence[Article]) -> dict[Topic, int]:
    """How many more articles each topic needs."""
    have = Counter(a.topic for a in articles)
    return {topic: wanted - have[topic] for topic, wanted in WANTED.items() if have[topic] < wanted}
