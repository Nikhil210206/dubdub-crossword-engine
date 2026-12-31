"""Small text rules shared by the creator's checks."""

from __future__ import annotations

import re


def letters_only(text: str) -> str:
    """Exactly how the official checker compares clues and answers.

    The player's engine keeps its own copy, because its source is part of the frozen hash.
    """
    return re.sub(r"[^a-z]", "", text.lower())
