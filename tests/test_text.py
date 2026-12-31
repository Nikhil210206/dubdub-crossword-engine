"""Accents must neither hide a leaked answer nor spoil a right guess."""

from __future__ import annotations

import pytest

from crossword.checker import check_errors
from crossword.models import Puzzle
from crossword.player.engine import Game, LeakError
from crossword.player.persona import _clean
from crossword.text import fold_accents, gives_away


@pytest.mark.parametrize(
    "written, letters", [("Beyoncé", "BEYONCE"), ("Mbappé", "MBAPPE"), ("Ødegaard", "ODEGAARD"), ("São Paulo", "SAOPAULO")]
)
def test_accented_guesses_keep_every_letter(written, letters):
    assert _clean(written) == letters


@pytest.mark.parametrize(
    "clue, answer, leaks",
    [
        ("A trail erased", "TRAILER", True),  # the checker's own rule, across a word break
        ("Beyoncé's new tour", "BEYONCE", True),  # the checker misses this one
        ("Martin Ødegaard's club", "ODEGAARD", True),
        ("A naïve plan", "NAVE", True),  # only the checker's rule sees this, so both rules are needed
        ("She sang at the final", "BEYONCE", False),
    ],
)
def test_gives_away(clue, answer, leaks):
    assert gives_away(clue, answer) is leaks


def test_plain_text_is_not_changed():
    assert fold_accents("It's 5-6, OK?") == "It's 5-6, OK?"


def test_the_engine_refuses_an_accented_leak_that_the_official_checker_accepts(sample):
    answer = sample["words"][0]["answer"]
    vowel = next(i for i, ch in enumerate(answer) if ch in "AEIOU")
    accented = answer[:vowel] + {"A": "á", "E": "é", "I": "í", "O": "ó", "U": "ú"}[answer[vowel]] + answer[vowel + 1 :]
    sample["words"][0]["clue"] = f"All about {accented}"
    assert check_errors(sample) == []
    with pytest.raises(LeakError):
        Game(Puzzle.model_validate(sample).words, 3)
