"""The game engine: pure Python, and it must agree with the official checker move by move."""

from __future__ import annotations

import random

import pytest
from helpers import minimal_puzzle, word_pool

from crossword.checker import check_errors
from crossword.config import PERSONAS
from crossword.creator.grid import build_layouts
from crossword.models import Puzzle
from crossword.player.engine import Game, clue_leaks, guess_problem

LIMITS = {p.name: p.miss_limit for p in PERSONAS}


@pytest.fixture
def words(sample):
    return Puzzle.model_validate(sample).words


def test_replaying_the_official_plays_gives_the_official_results(sample, words):
    for play in sample["plays"]:
        game = Game(words, LIMITS[play["persona"]])
        for attempt in play["attempts"]:
            game.attempt(attempt["word"], attempt["guess"])
        assert game.finished
        assert game.play(play["persona"]).model_dump() == play


def test_correct_answers_fill_in_crossing_letters(words):
    game = Game(words, 3)
    pattern = lambda word_id: {c.id: c.pattern for c in game.view().clues}[word_id]
    assert pattern("3A") == "_____"
    assert game.attempt("1D", "TRAILER") is True
    assert pattern("3A") == "A____"  # TRAILER and ALBUM share the A
    game.attempt("5D", "WRONG")
    assert pattern("3A") == "A____"  # a wrong guess writes nothing


def test_wrong_and_empty_guesses_are_misses_and_a_correct_one_resets(words):
    game = Game(words, 3)
    game.attempt("2D", "")
    game.attempt("5D", "MODEL")
    assert game.miss_streak == 2
    game.attempt("1D", "TRAILER")
    assert game.miss_streak == 0 and not game.gave_up


def test_play_stops_at_the_miss_limit(words):
    game = Game(words, 3)
    for word_id in ("2D", "5D", "1D"):
        game.attempt(word_id, "")
    assert game.gave_up and game.finished
    with pytest.raises(ValueError, match="over"):
        game.attempt("3A", "ALBUM")


def test_giving_up_on_the_very_last_word_counts(words):
    game = Game(words, 3)
    order = [w for w in words if w.id not in ("8A", "4D", "6D")] + [w for w in words if w.id in ("8A", "4D", "6D")]
    for w in order[:5]:
        game.attempt(w.id, w.answer)
    for w in order[5:]:
        game.attempt(w.id, "")
    play = game.play("sports_fan")
    assert play.gave_up is True and play.words_solved == 5 and len(play.attempts) == 8


def test_each_word_gets_one_attempt(words):
    game = Game(words, 6)
    game.attempt("1D", "")
    assert "1D" not in {c.id for c in game.view().clues}
    with pytest.raises(ValueError, match="1D"):
        game.attempt("1D", "TRAILER")


@pytest.mark.parametrize("persona", sorted(LIMITS))
def test_random_games_always_satisfy_the_official_checker(persona):
    rng = random.Random(f"games:{persona}")
    for i in range(60):
        puzzle = minimal_puzzle(build_layouts(word_pool(rng), seed=i, max_layouts=1)[0])
        skill = rng.random()
        plays = []
        for name, limit in LIMITS.items():
            game = Game(Puzzle.model_validate(puzzle).words, limit)
            answers = {w["id"]: w["answer"] for w in puzzle["words"]}
            while not game.finished:
                clue = rng.choice(game.view().clues)
                game.attempt(clue.id, answers[clue.id] if rng.random() < skill else rng.choice(["", "ZZZZ"]))
            plays.append(game.play(name).model_dump())
        assert check_errors({**puzzle, "plays": plays}) == []


@pytest.mark.parametrize(
    "pattern, guess, problem",
    [
        ("_____", "ALBUM", None),
        ("A____", "ALBUM", None),
        ("_____", "", None),  # passing is always allowed
        ("_____", "ALBUMS", "6 letters"),
        ("B____", "ALBUM", "known letters"),
    ],
)
def test_guess_problem(pattern, guess, problem):
    found = guess_problem(pattern, guess)
    assert found is None if problem is None else problem in found


def test_the_view_cannot_carry_an_answer(words):
    view = Game(words, 3).view()
    assert set(type(view.clues[0]).model_fields) == {"id", "direction", "length", "pattern", "clue"}


def test_clue_leaks_finds_answers_inside_any_clue(words):
    assert clue_leaks(words) == []
    leaky = words[0].model_copy(update={"clue": "An act orchestrated by a performer"})  # hides ACTOR
    assert clue_leaks([leaky, *words[1:]]) == [("1D", "ACTOR")]
