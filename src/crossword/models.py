"""Typed puzzle and play models. `Puzzle.to_json_dict()` matches the starter format exactly."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Topic = Literal["sports", "entertainment", "current_affairs", "other"]
Direction = Literal["across", "down"]
Level = Literal["easy", "hard"]
PersonaName = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Article(StrictModel):
    """One news article. The body stays on this machine and is never committed."""

    id: str
    topic: Topic
    title: str
    url: str
    source: str
    published_date: str  # IST calendar day
    body: str


class Candidate(StrictModel):
    """A possible answer from the day's news."""

    answer: str = Field(pattern=r"^[A-Z]{3,9}$")
    topic: Topic
    article_id: str
    evidence: str
    in_headline: bool
    part_of_name: bool = False  # printed beside another name, as KOHLI is in "Virat Kohli"
    clues: dict[Level, str] = {}  # normally empty: clues are written after the grid is chosen


class Source(StrictModel):
    title: str
    url: str
    published_date: str


class Word(StrictModel):
    id: str
    direction: Direction
    row: int = Field(ge=1, le=9)
    col: int = Field(ge=1, le=9)
    answer: str = Field(pattern=r"^[A-Z]{3,9}$")
    clue: str = Field(min_length=1)
    topic: Topic
    source: Source


class Attempt(StrictModel):
    word: str
    guess: str  # empty means the player had no answer; it counts as a miss


class Play(StrictModel):
    persona: PersonaName
    attempts: list[Attempt]
    gave_up: bool
    words_solved: int


class Puzzle(StrictModel):
    puzzle_id: str = Field(min_length=1)
    news_date: str
    grid: list[str]
    words: list[Word]
    plays: list[Play]

    def to_json_dict(self) -> dict:
        return self.model_dump(mode="json")
