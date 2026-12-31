from __future__ import annotations

import random

from wordfreq import top_n_list

from crossword.checker import stub_plays
from crossword.creator.grid import Layout

WORDS = [w.upper() for w in top_n_list("en", 6000) if w.isascii() and w.isalpha() and 4 <= len(w) <= 8]


def word_pool(rng: random.Random, size: int = 40) -> list[str]:
    return rng.sample(WORDS, size)


def minimal_puzzle(layout: Layout) -> dict:
    """Wraps a layout in the smallest puzzle the official checker accepts."""
    source = {"title": "Test", "url": "https://example.com/a", "published_date": "2026-12-18"}
    return {
        "puzzle_id": "test-1",
        "news_date": "2026-12-18",
        "grid": layout.rows(),
        "words": [
            {
                "id": w.id,
                "direction": w.direction,
                "row": w.row,
                "col": w.col,
                "answer": w.answer,
                "clue": "123",  # no letters, so it can never contain the answer
                "topic": "other",
                "source": source,
            }
            for w in layout.numbered()
        ],
        "plays": stub_plays(),
    }
