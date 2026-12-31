"""The official checker, imported from the untouched starter file and used as a hard gate."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Callable
from functools import lru_cache

from crossword.config import PERSONAS, STARTER_DIR

STARTER_SHA256 = {
    "check_puzzle.py": "f58904bcb1d9f8ab0527a071b03c24d5f310ffdf72af5cc2318b51d5abd18d1b",
    "sample_puzzle.json": "a888c616d318811f1b6115e934fb1357fb4f59f09a48faf034de6f0670dbc90e",
}


class PuzzleRejected(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@lru_cache(maxsize=1)
def _official_check() -> Callable[[dict], list[str]]:
    path = STARTER_DIR / "check_puzzle.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != STARTER_SHA256["check_puzzle.py"]:
        raise RuntimeError(f"{path} has been modified; restore the original starter file")
    spec = importlib.util.spec_from_file_location("starter_check_puzzle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check


def check_errors(puzzle: dict) -> list[str]:
    """Same behaviour as running check_puzzle.py on a file, including its bad-format handling."""
    try:
        return _official_check()(puzzle)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return [f"bad format: {type(exc).__name__}: {exc}"]


def require_valid(puzzle: dict) -> None:
    errors = check_errors(puzzle)
    if errors:
        raise PuzzleRejected(errors)


def stub_plays() -> list[dict]:
    """Empty but valid plays, so a puzzle can be checked before anyone has played it."""
    return [{"persona": p.name, "attempts": [], "gave_up": False, "words_solved": 0} for p in PERSONAS]
