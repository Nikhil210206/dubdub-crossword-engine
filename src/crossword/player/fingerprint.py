"""One hash over everything that decides how the player behaves."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

from crossword.config import PERSONAS, PLAYER_SPEC
from crossword.llm.cache import request_hash
from crossword.llm.client import strict_schema
from crossword.models import Article
from crossword.player.engine import ClueView, PuzzleView
from crossword.player.persona import move_schema
from crossword.player.prompts import puzzle_prompt, reading_prompt

# Re-pin only on dev days, and never once the official training run has started.
FROZEN_FINGERPRINT = "bc303a6277fcf8a83a9d27b9042b7c5c27477c267ed062789d40b4072e774fe6"


# How the player plays is code as well as prompts, so these files are part of the hash.
PLAYER_SOURCES = ("engine.py", "persona.py", "prompts.py")


def _source_hashes() -> dict[str, str]:
    folder = Path(__file__).parent
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in PLAYER_SOURCES}


def _example_articles() -> list[Article]:
    return [
        Article(
            id=topic,
            topic=topic,
            title=f"{topic} headline",
            url="https://example.com",
            source="Example",
            published_date="2026-12-18",
            body=" ".join(f"{topic}{i}" for i in range(1000)),
        )
        for topic in ("sports", "entertainment", "current_affairs", "other")
    ]


def player_fingerprint() -> str:
    """Hashes real rendered prompts, so a change in the formatting code is caught as well as a template edit."""
    view = PuzzleView(clues=[ClueView(id="1A", direction="across", length=5, pattern="A____", clue="Example clue")])
    return request_hash(
        {
            "spec": asdict(PLAYER_SPEC),
            "personas": [asdict(p) for p in PERSONAS],
            "reading": [reading_prompt(p, _example_articles()) for p in PERSONAS],
            "puzzle": puzzle_prompt(view),
            "retry": puzzle_prompt(view, "example problem"),
            "schema": strict_schema(move_schema(["1A", "2D"])),
            "sources": _source_hashes(),
        }
    )


def require_frozen_player() -> None:
    if player_fingerprint() != FROZEN_FINGERPRINT:
        raise RuntimeError("the player's prompt or settings changed since it was frozen")
