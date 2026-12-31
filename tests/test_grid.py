from __future__ import annotations

import os
import random
import subprocess
import sys

import pytest
from helpers import WORDS, minimal_puzzle, word_pool

from crossword.checker import check_errors
from crossword.creator.grid import (
    ACROSS,
    DOWN,
    Board,
    Layout,
    Placement,
    build_layouts,
    build_layouts_parallel,
)


@pytest.mark.parametrize("batch", range(4))
def test_200_random_builds_all_pass_the_official_checker(batch):
    rng = random.Random(1000 + batch)
    built = 0
    for i in range(50):
        layouts = build_layouts(word_pool(rng), seed=f"{batch}:{i}", max_layouts=1)
        assert layouts, "no layout found from a 40-word pool"
        assert check_errors(minimal_puzzle(layouts[0])) == []
        built += 1
    assert built == 50


def board_with(*placements: Placement) -> Board:
    board = Board()
    for p in placements:
        board.place(p)
    return board


BASE = Placement(4, 2, ACROSS, "MEDAL")  # row 4, columns 2 to 6


@pytest.mark.parametrize(
    "bad, reason",
    [
        (Placement(5, 2, ACROSS, "ACTOR"), "runs alongside the word above"),
        (Placement(3, 6, ACROSS, "GOAL"), "overlaps the row above at its last cell"),
        (Placement(4, 7, ACROSS, "GO"), "starts right after a word ends"),
        (Placement(4, 0, ACROSS, "GO"), "ends right before a word starts"),
        (Placement(0, 2, DOWN, "GOAL"), "ends right above a letter"),
        (Placement(5, 2, DOWN, "GOAL"), "starts right below a letter"),
        (Placement(3, 2, DOWN, "GOAL"), "crosses on a different letter"),
        (Placement(4, 2, ACROSS, "MEDALS"), "lies on top of a word in the same direction"),
        (Placement(0, 8, DOWN, "GOAL"), "is not connected"),
        (Placement(7, 3, DOWN, "EVENT"), "leaves the grid"),
    ],
)
def test_illegal_placements_are_rejected(bad, reason):
    board = board_with(BASE)
    assert board.crossings_if_placed(bad) is None, reason
    with pytest.raises(ValueError):
        board.place(bad)


def test_true_crossing_is_accepted_and_undo_restores_the_board():
    board = board_with(BASE)
    before = dict(board.letters)
    crossing = Placement(3, 3, DOWN, "MERGER")  # shares the E of MEDAL
    assert board.crossings_if_placed(crossing) == 1
    board.place(crossing)
    board.undo()
    assert board.letters == before
    assert board.crossings_if_placed(crossing) == 1


def test_the_checker_agrees_that_touching_words_are_illegal():
    """Forces two words side by side, bypassing Board, to show the gate would also catch it."""
    layout = build_layouts(word_pool(random.Random(5)), seed=5, max_layouts=1)[0]
    puzzle = minimal_puzzle(layout)
    rows = [list(r) for r in puzzle["grid"]]
    r, c = next((r, c) for r in range(9) for c in range(8) if rows[r][c] != "#" and rows[r][c + 1] == "#")
    rows[r][c + 1] = "Q"
    puzzle["grid"] = ["".join(r) for r in rows]
    assert check_errors(puzzle)


def test_numbering_matches_the_official_sample(sample):
    placements = tuple(
        sorted(Placement(w["row"] - 1, w["col"] - 1, w["direction"], w["answer"]) for w in sample["words"])
    )
    layout = Layout(placements)
    assert layout.rows() == sample["grid"]
    expected = [(w["id"], w["direction"], w["row"], w["col"], w["answer"]) for w in sample["words"]]
    assert [(w.id, w.direction, w.row, w.col, w.answer) for w in layout.numbered()] == expected


def test_across_and_down_words_can_share_a_number():
    layout = Layout(tuple(sorted([Placement(0, 0, ACROSS, "MEDAL"), Placement(0, 0, DOWN, "MERGER")])))
    assert [w.id for w in layout.numbered()] == ["1A", "1D"]
    assert layout.crossings() == {"MEDAL": 1, "MERGER": 1}


def test_layouts_are_distinct_and_repeatable():
    pool = word_pool(random.Random(9))
    first = build_layouts(pool, seed=1, max_layouts=30)
    assert len(first) == 30 == len(set(first))
    assert build_layouts(list(reversed(pool)), seed=1, max_layouts=30) == first
    assert build_layouts(pool, seed=2, max_layouts=30) != first


def test_results_do_not_depend_on_pythons_hash_seed():
    code = (
        "from crossword.creator.grid import build_layouts;"
        f"print(build_layouts({word_pool(random.Random(9))!r}, 1, 10))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": s}, capture_output=True, text=True, check=True
        ).stdout
        for s in ("1", "2")
    }
    assert len(outputs) == 1


def test_parallel_build_is_repeatable_and_valid():
    pool = word_pool(random.Random(11))
    layouts = build_layouts_parallel(pool, seed=3, max_layouts=40, workers=2)
    assert layouts == build_layouts_parallel(pool, seed=3, max_layouts=40, workers=2)
    assert all(check_errors(minimal_puzzle(layout)) == [] for layout in layouts)


def test_too_few_words_gives_no_layouts():
    assert build_layouts(WORDS[:7], seed=1, max_layouts=1) == []
