"""The rules of play. Pure Python: no LLM calls. The engine holds the answers; players only get a view."""

from __future__ import annotations

import re
from collections.abc import Sequence

from crossword.config import GRID_SIZE
from crossword.models import Attempt, Play, StrictModel, Word

UNKNOWN = "_"


class LeakError(ValueError):
    """A clue gives away an answer in the same puzzle."""


class ClueView(StrictModel):
    """Everything a player may know about an open word. There is deliberately no answer field."""

    id: str
    direction: str
    length: int
    pattern: str  # known letters, with _ for unknown ones
    clue: str


class PuzzleView(StrictModel):
    clues: list[ClueView]


def _letters_only(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def clue_leaks(words: Sequence[Word]) -> list[tuple[str, str]]:
    """(clue id, answer) for every answer found inside any clue, using the checker's letters-only rule."""
    return [(w.id, other.answer) for w in words for other in words if other.answer.lower() in _letters_only(w.clue)]


def guess_problem(pattern: str, guess: str) -> str | None:
    """Why a guess cannot fit, or None if it can. An empty guess (a pass) is always allowed."""
    if not guess:
        return None
    if len(guess) != len(pattern):
        return f"{guess} has {len(guess)} letters, but the answer has {len(pattern)}"
    if any(known not in (UNKNOWN, ch) for known, ch in zip(pattern, guess)):
        return f"{guess} does not fit the known letters {' '.join(pattern)}"
    return None


class Game:
    """One persona's game. Each word gets one attempt, and play stops at the miss limit."""

    def __init__(self, words: Sequence[Word], miss_limit: int):
        if leaks := clue_leaks(words):
            raise LeakError(f"clues give away answers: {leaks}")
        self._words = {w.id: w for w in words}
        self._known: dict[tuple[int, int], str] = {}
        self.miss_limit = miss_limit
        self.miss_streak = 0
        self.solved: list[str] = []
        self.attempts: list[Attempt] = []

    @staticmethod
    def _cells(word: Word) -> list[tuple[int, int]]:
        dr, dc = (0, 1) if word.direction == "across" else (1, 0)
        return [(word.row + dr * i, word.col + dc * i) for i in range(len(word.answer))]

    @property
    def gave_up(self) -> bool:
        # Also true when the limit is reached on the very last word, as the checker requires.
        return self.miss_streak >= self.miss_limit

    @property
    def finished(self) -> bool:
        return self.gave_up or len(self.attempts) == len(self._words)

    def view(self) -> PuzzleView:
        tried = {a.word for a in self.attempts}
        return PuzzleView(
            clues=[
                ClueView(
                    id=w.id,
                    direction=w.direction,
                    length=len(w.answer),
                    pattern="".join(self._known.get(cell, UNKNOWN) for cell in self._cells(w)),
                    clue=w.clue,
                )
                for w in self._words.values()
                if w.id not in tried
            ]
        )

    def attempt(self, word_id: str, guess: str) -> bool:
        """Checks one guess straight away. A correct answer writes its letters into the grid."""
        if self.finished:
            raise ValueError("the game is over")
        if word_id not in self._words or any(a.word == word_id for a in self.attempts):
            raise ValueError(f"{word_id} is not open")
        word = self._words[word_id]
        self.attempts.append(Attempt(word=word_id, guess=guess))
        if guess != word.answer:
            self.miss_streak += 1
            return False
        self.miss_streak = 0
        self.solved.append(word_id)
        self._known.update(zip(self._cells(word), word.answer))
        return True

    def play(self, persona: str) -> Play:
        return Play(persona=persona, attempts=self.attempts, gave_up=self.gave_up, words_solved=len(self.solved))

    def grid_text(self) -> str:
        """The grid as the player sees it: known letters, _ for unknown cells, . for blocks."""
        open_cells = {cell for w in self._words.values() for cell in self._cells(w)}
        cell_text = lambda cell: self._known.get(cell, UNKNOWN) if cell in open_cells else "."
        size = range(1, GRID_SIZE + 1)
        return "\n".join(" ".join(cell_text((r, c)) for c in size) for r in size)
