"""Places 8 answers on the 9x9 grid and numbers them. Pure Python: no LLM calls, no clock.

Every run of 2+ letters in the grid counts as a word, so a new word may touch existing
letters only where it truly crosses them.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from crossword.config import GRID_SIZE, WORDS_PER_PUZZLE

ACROSS, DOWN = "across", "down"
_STEP = {ACROSS: (0, 1), DOWN: (1, 0)}
_OTHER = {ACROSS: DOWN, DOWN: ACROSS}
EMPTY = "#"

BRANCHES = 3  # options tried at each step before backtracking
NODES_PER_START = 40  # search steps before giving up on a starting word


@dataclass(frozen=True, order=True)
class Placement:
    row: int  # 0-based
    col: int  # 0-based
    direction: str
    answer: str

    def cells(self) -> list[tuple[int, int]]:
        dr, dc = _STEP[self.direction]
        return [(self.row + dr * i, self.col + dc * i) for i in range(len(self.answer))]


@dataclass(frozen=True)
class NumberedWord:
    id: str
    direction: str
    row: int  # 1-based, as in the puzzle file
    col: int  # 1-based
    answer: str


@dataclass(frozen=True)
class Layout:
    placements: tuple[Placement, ...]  # sorted, so equal layouts compare equal

    @property
    def answers(self) -> tuple[str, ...]:
        return tuple(p.answer for p in self.placements)

    def rows(self) -> list[str]:
        letters = {cell: ch for p in self.placements for cell, ch in zip(p.cells(), p.answer)}
        return ["".join(letters.get((r, c), EMPTY) for c in range(GRID_SIZE)) for r in range(GRID_SIZE)]

    def numbered(self) -> list[NumberedWord]:
        """Standard numbering: scan row by row; every cell where a word starts gets the next number."""
        starts = sorted({(p.row, p.col) for p in self.placements})
        number = {start: i for i, start in enumerate(starts, 1)}
        words = [
            NumberedWord(f"{number[p.row, p.col]}{p.direction[0].upper()}", p.direction, p.row + 1, p.col + 1, p.answer)
            for p in self.placements
        ]
        return sorted(words, key=lambda w: (int(w.id[:-1]), w.id[-1]))

    def crossings(self) -> dict[str, int]:
        """How many letters each answer shares with other words."""
        seen: dict[tuple[int, int], int] = defaultdict(int)
        for p in self.placements:
            for cell in p.cells():
                seen[cell] += 1
        return {p.answer: sum(seen[cell] > 1 for cell in p.cells()) for p in self.placements}


class Board:
    """A partly filled grid that only accepts legal placements."""

    def __init__(self) -> None:
        self.letters: dict[tuple[int, int], str] = {}
        self.covered: dict[tuple[int, int], set[str]] = {}  # directions of the words through a cell
        self.placements: list[Placement] = []

    def crossings_if_placed(self, p: Placement) -> int | None:
        """Number of true crossings, or None if the placement would break a rule."""
        dr, dc = _STEP[p.direction]
        cells = p.cells()
        (r0, c0), (r1, c1) = cells[0], cells[-1]
        if r0 < 0 or c0 < 0 or r1 >= GRID_SIZE or c1 >= GRID_SIZE:
            return None
        if (r0 - dr, c0 - dc) in self.letters or (r1 + dr, c1 + dc) in self.letters:
            return None  # would lengthen this word or another one
        crossings = 0
        for (r, c), ch in zip(cells, p.answer):
            present = self.letters.get((r, c))
            if present is None:
                if (r + dc, c + dr) in self.letters or (r - dc, c - dr) in self.letters:
                    return None  # side-by-side contact would create an extra word
            elif present != ch or p.direction in self.covered[r, c]:
                return None
            else:
                crossings += 1
        if self.placements and crossings == 0:
            return None  # would be disconnected
        return crossings

    def place(self, p: Placement) -> None:
        if self.crossings_if_placed(p) is None:
            raise ValueError(f"illegal placement: {p}")
        for cell, ch in zip(p.cells(), p.answer):
            self.letters[cell] = ch
            self.covered.setdefault(cell, set()).add(p.direction)
        self.placements.append(p)

    def undo(self) -> None:
        p = self.placements.pop()
        for cell in p.cells():
            self.covered[cell].discard(p.direction)
            if not self.covered[cell]:
                del self.covered[cell], self.letters[cell]


LetterIndex = dict[str, list[tuple[str, int]]]


def _letter_index(answers: Sequence[str]) -> LetterIndex:
    index: LetterIndex = defaultdict(list)
    for answer in answers:
        for i, ch in enumerate(answer):
            index[ch].append((answer, i))
    return index


def _options(board: Board, index: LetterIndex) -> list[tuple[int, Placement]]:
    """Every legal next placement with its crossing count, in a fixed order."""
    used = {p.answer for p in board.placements}
    found: dict[Placement, int] = {}
    for (r, c), ch in board.letters.items():
        if len(board.covered[r, c]) == 2:
            continue
        direction = _OTHER[next(iter(board.covered[r, c]))]
        dr, dc = _STEP[direction]
        for answer, i in index.get(ch, ()):
            if answer in used:
                continue
            placement = Placement(r - dr * i, c - dc * i, direction, answer)
            if placement not in found and (n := board.crossings_if_placed(placement)):
                found[placement] = n
    return [(n, p) for p, n in found.items()]


def _pick(options: list[tuple[int, Placement]], rng: random.Random, k: int) -> list[Placement]:
    """Up to k different options, favouring those with more crossings."""
    pool, picked = list(options), []
    while pool and len(picked) < k:
        i = rng.choices(range(len(pool)), weights=[n * n for n, _ in pool])[0]
        picked.append(pool.pop(i)[1])
    return picked


def _search(board: Board, index: LetterIndex, rng: random.Random, n_words: int, budget: list[int]) -> bool:
    if len(board.placements) == n_words:
        return True
    if budget[0] <= 0:
        return False
    budget[0] -= 1
    for placement in _pick(_options(board, index), rng, BRANCHES):
        board.place(placement)
        if _search(board, index, rng, n_words, budget):
            return True
        board.undo()
    return False


def iter_layouts(
    answers: Sequence[str], rng: random.Random, max_starts: int, n_words: int = WORDS_PER_PUZZLE
) -> Iterator[Layout]:
    """Yield a valid layout for each random start that works out."""
    pool = sorted({a for a in answers if len(a) <= GRID_SIZE})
    if len(pool) < n_words:
        return
    index = _letter_index(pool)
    for _ in range(max_starts):
        first = rng.choice(pool)
        direction = rng.choice((ACROSS, DOWN))
        along, across = rng.randrange(GRID_SIZE - len(first) + 1), rng.randrange(GRID_SIZE)
        row, col = (across, along) if direction == ACROSS else (along, across)
        board = Board()
        board.place(Placement(row, col, direction, first))
        if _search(board, index, rng, n_words, [NODES_PER_START]):
            yield Layout(tuple(sorted(board.placements)))


def build_layouts(answers: Sequence[str], seed: int | str, max_layouts: int, max_starts: int = 20_000) -> list[Layout]:
    """Up to `max_layouts` different valid layouts. The same inputs always give the same list."""
    rng = random.Random(f"grid:{seed}")
    found: dict[Layout, None] = {}  # a dict keeps the order stable; a set would not
    for layout in iter_layouts(answers, rng, max_starts):
        found.setdefault(layout)
        if len(found) >= max_layouts:
            break
    return list(found)


def _worker(job: tuple[Sequence[str], str, int, int]) -> list[Layout]:
    return build_layouts(*job)


def build_layouts_parallel(
    answers: Sequence[str], seed: int, max_layouts: int, workers: int = 4, max_starts: int = 20_000
) -> list[Layout]:
    """Same as `build_layouts`, split over processes. Stops on counts, never on time, so it stays repeatable."""
    share = -(-max_layouts // workers)
    jobs = [(tuple(answers), f"{seed}:{i}", share, max_starts // workers) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(_worker, jobs))
    return list(dict.fromkeys(layout for batch in batches for layout in batch))[:max_layouts]
