"""The simulator must be exactly right, so it is checked against brute force and the real game engine."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from crossword.creator.simulate import simulate
from crossword.models import Puzzle
from crossword.player.engine import Game


def brute_force(probs, limit):
    """Adds up all 2^n hit/miss patterns, playing the most likely word first."""
    ordered = sorted(probs, reverse=True)
    dist, gave_up = [0.0] * (len(probs) + 1), 0.0
    for hits in itertools.product((True, False), repeat=len(probs)):
        chance = math.prod(p if hit else 1 - p for p, hit in zip(ordered, hits))
        solved = streak = 0
        for hit in hits:
            if streak == limit:
                break
            solved, streak = (solved + 1, 0) if hit else (solved, streak + 1)
        dist[solved] += chance
        gave_up += chance * (streak == limit)
    return dist, gave_up


@pytest.mark.parametrize("limit", [3, 4, 6])
def test_matches_brute_force(limit):
    rng = random.Random(limit)
    for _ in range(40):
        probs = [rng.choice([0.0, 0.05, 0.3, 0.5, 0.85, 1.0, rng.random()]) for _ in range(8)]
        outcome, (dist, gave_up) = simulate(probs, limit), brute_force(probs, limit)
        assert outcome.distribution == pytest.approx(dist, abs=1e-12)
        assert outcome.p_gave_up == pytest.approx(gave_up, abs=1e-12)
        assert outcome.expected_solved == pytest.approx(sum(k * p for k, p in enumerate(dist)))
        assert outcome.p_in_band == pytest.approx(dist[5] + dist[6])


def test_agrees_with_the_real_game_engine(sample):
    """Every hit/miss pattern on the official sample gives the same score in the engine."""
    words = Puzzle.model_validate(sample).words
    for hits in itertools.product((True, False), repeat=8):
        game = Game(words, 3)
        for word, hit in zip(words, hits):
            if not game.finished:
                game.attempt(word.id, word.answer if hit else "")
        # Certain hits and misses in this exact order: brute-force the same pattern.
        solved = streak = 0
        for hit in hits:
            if streak == 3:
                break
            solved, streak = (solved + 1, 0) if hit else (solved, streak + 1)
        play = game.play("sports_fan")
        assert (play.words_solved, play.gave_up) == (solved, streak == 3)


def test_simple_cases():
    assert simulate([1.0] * 8, 3).distribution[8] == 1
    nothing = simulate([0.0] * 8, 3)
    assert nothing.distribution[0] == 1 and nothing.p_gave_up == 1
    five_then_misses = simulate([1.0] * 5 + [0.0] * 3, 3)
    assert five_then_misses.p_in_band == 1 and five_then_misses.p_gave_up == 1  # like the official sports_fan


def test_the_order_of_the_words_does_not_matter():
    probs = [0.9, 0.2, 0.6, 0.4, 0.8, 0.1, 0.7, 0.5]
    assert simulate(probs, 3) == simulate(sorted(probs), 3)


def test_impossible_rates_are_refused():
    with pytest.raises(ValueError):
        simulate([0.5, 1.2], 3)
