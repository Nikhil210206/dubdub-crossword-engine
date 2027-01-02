"""The whole learning loop on synthetic players whose true solve rates we control. No LLM, no news."""

from __future__ import annotations

import random

import pytest
from test_optimise import layouts_for, make_candidates

from crossword.config import PERSONAS
from crossword.creator.optimise import choose_puzzle
from crossword.creator.player_model import BUCKETS, Observation, PlayerModel, brier_score, bucket_for
from crossword.creator.simulate import simulate

STRONGER = dict(zip(BUCKETS, (0.97, 0.95, 0.90, 0.95, 0.90, 0.80, 0.75, 0.75, 0.50), strict=True))
WEAKER = dict(zip(BUCKETS, (0.70, 0.60, 0.45, 0.55, 0.45, 0.30, 0.25, 0.25, 0.05), strict=True))


# Roughly what practice plays on development days looked like: part of a name is much harder from a headline.
NAME_GAP = dict(zip(BUCKETS, (0.85, 0.71, 0.65, 0.76, 0.38, 0.60, 0.30, 0.30, 0.10), strict=True))
TRIALS = 5  # one trial is mostly luck, so each claim is checked on the average of several


@pytest.mark.parametrize("truth", [STRONGER, WEAKER, NAME_GAP], ids=["stronger than believed", "weaker than believed", "name gap"])
def test_five_rounds_of_plays_beat_the_frozen_creator(truth):
    trials = [one_trial(truth, n) for n in range(TRIALS)]
    for score in ("in_target", "error"):
        learned, frozen = (sum(t[arm][score] for t in trials) / TRIALS for arm in ("learned", "frozen"))
        assert learned > frozen if score == "in_target" else learned < frozen, score


def one_trial(truth, number: int) -> dict[str, dict[str, float]]:
    """Learns from 5 days, then compares both creators on 4 new days."""
    rng = random.Random(f"synthetic players {number}")
    days = [(c, layouts_for(c, 25)) for c in (make_candidates(1000 * number + n) for n in range(9))]

    def play(plan, candidates):
        by_answer, results, in_band = {c.answer: c for c in candidates}, [], 0.0
        for persona in PERSONAS:
            words = [(by_answer[a], level) for a, level in plan.levels.items()]
            buckets = [bucket_for(persona, c.topic, level, c.in_headline, c.part_of_name) for c, level in words]
            buckets.sort(key=truth.get, reverse=True)
            in_band += simulate([truth[b] for b in buckets], persona.miss_limit).p_in_band
            streak = 0
            for bucket in buckets:
                solved = rng.random() < truth[bucket]
                results.append(Observation(persona=persona.name, bucket=bucket, solved=solved))
                streak = 0 if solved else streak + 1
                if streak == persona.miss_limit:
                    break
        return results, in_band

    frozen = learned = PlayerModel()
    for candidates, layouts in days[:5]:
        learned = learned.updated(play(choose_puzzle(layouts, candidates, learned), candidates)[0])

    scores, results = {"learned": 0.0, "frozen": 0.0}, []
    for candidates, layouts in days[5:]:
        for name, model in (("learned", learned), ("frozen", frozen)):
            played, in_band = play(choose_puzzle(layouts, candidates, model), candidates)
            scores[name] += in_band
            results += played
    return {
        name: {"in_target": scores[name], "error": brier_score(model, results)} for name, model in (("learned", learned), ("frozen", frozen))
    }
