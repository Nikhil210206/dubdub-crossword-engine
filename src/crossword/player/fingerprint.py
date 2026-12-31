"""One hash over everything that decides how the player behaves."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

from crossword.config import PERSONAS, PLAYER_SPEC
from crossword.llm.cache import request_hash
from crossword.llm.client import MAX_ATTEMPTS, ollama_body, strict_schema
from crossword.models import Article
from crossword.player.engine import ClueView, PuzzleView
from crossword.player.persona import move_schema
from crossword.player.prompts import puzzle_prompt, reading_prompt

# Re-pin only on dev days, and never once the official training run has started.
FROZEN_FINGERPRINT = "2efe5af7c8519a4516675ade0e8f67062a5fa554a3e418c8da0678c1dabf5727"


# How the player plays is code as well as prompts, so these files are part of the hash.
PLAYER_SOURCES = ("player/engine.py", "player/persona.py", "player/prompts.py", "text.py")


def _source_hashes() -> dict[str, str]:
    folder = Path(__file__).parents[1]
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
            "request": ollama_body(PLAYER_SPEC, [{"role": "user", "content": "example"}], {}, PLAYER_SPEC.seed),
            "tries": MAX_ATTEMPTS,
            "sources": _source_hashes(),
        }
    )


def require_frozen_player() -> None:
    if player_fingerprint() != FROZEN_FINGERPRINT:
        raise RuntimeError("the player's prompt or settings changed since it was frozen")
