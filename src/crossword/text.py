"""Text rules shared by the player and the creator.

This file is part of the player's frozen hash. Rules that only the creator needs belong in creator/.
"""

from __future__ import annotations

import re
import unicodedata

# Letters that Unicode does not split into a base letter plus an accent.
_SPECIAL = str.maketrans(
    {"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ß": "ss"}
)


def fold_accents(text: str) -> str:
    """Beyoncé -> Beyonce, Ødegaard -> Odegaard."""
    split = unicodedata.normalize("NFKD", text.translate(_SPECIAL))
    return "".join(ch for ch in split if not unicodedata.combining(ch))


def letters_only(text: str) -> str:
    """Exactly how the official checker compares clues and answers."""
    return re.sub(r"[^a-z]", "", text.lower())


def gives_away(clue: str, answer: str) -> bool:
    """The checker's rule, plus one it misses: it reads "Beyoncé" as "beyonc", so BEYONCE would slip through."""
    word = answer.lower()
    return word in letters_only(clue) or word in letters_only(fold_accents(clue))
