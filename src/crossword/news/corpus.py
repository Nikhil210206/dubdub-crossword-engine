"""One day's articles: the same corpus feeds the creator and the player."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import model_validator

from crossword.config import NEWS_DIR
from crossword.models import Article, StrictModel
from crossword.news.commoncrawl import write_atomically


class DayNews(StrictModel):
    news_date: str
    articles: list[Article]

    @model_validator(mode="after")
    def _all_from_this_day(self) -> DayNews:
        wrong = [a.id for a in self.articles if a.published_date != self.news_date]
        if wrong:
            raise ValueError(f"articles not published on {self.news_date}: {wrong}")
        return self


def day_path(day: date | str) -> Path:
    return NEWS_DIR / f"{day}.json"


def load_day(path: Path) -> DayNews:
    return DayNews.model_validate_json(path.read_text(encoding="utf-8"))


def save_day(news: DayNews) -> Path:
    path = day_path(news.news_date)
    write_atomically(path, news.model_dump_json(indent=1).encode("utf-8"))
    return path
