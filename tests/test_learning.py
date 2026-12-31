"""The whole learning loop on synthetic players whose true solve rates we control. No LLM, no news."""

from __future__ import annotations

import random

import pytest
from test_optimise import layouts_for, make_candidates

from crossword.config import PERSONAS
from crossword.creator.optimise import choose_puzzle
from crossword.creator.player_model import BUCKETS, Observation, PlayerModel, brier_score, bucket_for
from crossword.creator.simulate import simulate

STRONGER = dict(zip(BUCKETS, (0.97, 0.90, 0.95, 0.80, 0.75, 0.50)))
WEAKER = dict(zip(BUCKETS, (0.70, 0.45, 0.55, 0.30, 0.25, 0.05)))


@pytest.mark.parametrize("truth", [STRONGER, WEAKER], ids=["stronger than believed", "weaker than believed"])
def test_five_rounds_of_plays_beat_the_frozen_creator(truth):
    rng = random.Random("synthetic players")
    days = [(c, layouts_for(c, 40)) for c in (make_candidates(100 + n) for n in range(9))]

    def words_and_buckets(plan, candidates, persona):
        by_answer = {c.answer: c for c in candidates}
        for answer, level in plan.levels.items():
            c = by_answer[answer]
            yield bucket_for(persona, c.topic, level, c.in_headline)

    def play(plan, candidates):
        results, in_band = [], 0.0
        for persona in PERSONAS:
            buckets = sorted(words_and_buckets(plan, candidates, persona), key=truth.get, reverse=True)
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
    assert scores["learned"] > scores["frozen"]
    assert brier_score(learned, results) < brier_score(frozen, results)
