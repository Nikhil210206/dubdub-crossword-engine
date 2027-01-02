"""The optimiser: is its choice really the best, and does it always obey the puzzle rules?"""

from __future__ import annotations

import itertools
import random
from collections import Counter

import pytest
from helpers import WORDS, minimal_puzzle

from crossword.checker import check_errors
from crossword.config import MIN_BEST_RATE, PERSONAS
from crossword.creator.grid import build_layouts
from crossword.creator.optimise import NoPuzzleError, choose_puzzle, enjoyment
from crossword.creator.player_model import BUCKETS, Observation, PlayerModel, bucket_for
from crossword.creator.simulate import simulate
from crossword.models import Candidate

TOPICS = ("sports", "entertainment", "current_affairs", "other")


def make_candidates(seed: int, size: int = 32, topics=TOPICS, **changes) -> list[Candidate]:
    rng = random.Random(seed)
    return [
        Candidate(
            **{
                "answer": answer,
                "topic": topics[i % len(topics)],
                "article_id": f"a{i // 2}",
                "evidence": "x",
                "in_headline": rng.random() < 0.5,
                "part_of_name": i % 3 == 0,
                "clues": {"easy": "1", "hard": "2"},
                **changes,
            }
        )
        for i, answer in enumerate(rng.sample(WORDS, size))
    ]


def layouts_for(candidates, n=60, seed=0):
    return build_layouts([c.answer for c in candidates], seed, n)


def rate(model, persona, candidate, level):
    return model.rate(persona.name, bucket_for(persona, candidate.topic, level, candidate.in_headline, candidate.part_of_name))


def teach(bucket: str, solved: int, missed: int) -> list[Observation]:
    return [
        Observation(persona=p.name, bucket=b, solved=i < solved)
        for b in (bucket, f"{bucket}/part")
        if b in BUCKETS
        for p in PERSONAS
        for i in range(solved + missed)
    ]


def test_the_choice_is_the_best_one_by_brute_force():
    """Scores every layout and clue mix a slow, simple way and compares."""
    candidates, model = make_candidates(1), PlayerModel()
    by_answer = {c.answer: c for c in candidates}
    layouts = layouts_for(candidates, 12)
    best = -1.0
    for layout in layouts:
        words = [by_answer[a] for a in layout.answers]
        if any(not any(w.topic == p.topic for w in words) for p in PERSONAS):
            continue
        if max(Counter(w.article_id for w in words).values()) > 2:
            continue
        for levels in itertools.product(("easy", "hard"), repeat=8):
            if any(max(rate(model, p, w, l) for p in PERSONAS) < MIN_BEST_RATE for w, l in zip(words, levels)):
                continue
            total = sum(
                simulate([rate(model, p, w, l) for w, l in zip(words, levels)], p.miss_limit).p_in_band for p in PERSONAS
            )
            best = max(best, total + enjoyment(layout, words))
    plan = choose_puzzle(layouts, candidates, model)
    assert best > 0 and plan.score == pytest.approx(best)


@pytest.mark.parametrize("seed", range(4))
def test_every_chosen_puzzle_obeys_the_rules(seed):
    candidates, model = make_candidates(seed), PlayerModel()
    plan = choose_puzzle(layouts_for(candidates, seed=seed), candidates, model)
    words = {c.answer: c for c in candidates}
    chosen = [words[a] for a in plan.layout.answers]
    assert not plan.relaxed
    assert {p.topic for p in PERSONAS} <= {w.topic for w in chosen}
    assert max(Counter(w.article_id for w in chosen).values()) <= 2
    for w in chosen:
        assert max(rate(model, p, w, plan.levels[w.answer]) for p in PERSONAS) >= MIN_BEST_RATE
    assert check_errors(minimal_puzzle(plan.layout)) == []


def test_no_more_than_two_words_come_from_one_article():
    candidates = [c.model_copy(update={"article_id": f"a{i % 5}"}) for i, c in enumerate(make_candidates(9))]
    article = {c.answer: c.article_id for c in candidates}
    layouts = layouts_for(candidates, 400)
    most = lambda layout: max(Counter(article[a] for a in layout.answers).values())
    assert max(map(most, layouts)) > 2  # the limit has something to rule out
    allowed = [layout for layout in layouts if most(layout) <= 2]
    crowded = [layout for layout in layouts if most(layout) > 2]
    assert most(choose_puzzle(layouts, candidates, PlayerModel()).layout) <= 2 and allowed
    with pytest.raises(NoPuzzleError):
        choose_puzzle(crowded, candidates, PlayerModel())


def test_the_saved_prediction_matches_the_model():
    candidates, model = make_candidates(2), PlayerModel()
    plan = choose_puzzle(layouts_for(candidates), candidates, model)
    words = {c.answer: c for c in candidates}
    for persona in PERSONAS:
        predicted = plan.prediction[persona.name]
        rates = {a: rate(model, persona, words[a], plan.levels[a]) for a in plan.layout.answers}
        assert predicted.word_rates == pytest.approx(rates)
        assert predicted.p_in_band == pytest.approx(simulate(list(rates.values()), persona.miss_limit).p_in_band)
        assert predicted.expected_solved == pytest.approx(simulate(list(rates.values()), persona.miss_limit).expected_solved)


def test_a_clue_never_contains_another_answer_from_the_puzzle():
    candidates = make_candidates(3)
    layouts = layouts_for(candidates)
    first = choose_puzzle(layouts, candidates, PlayerModel())
    a, b = first.layout.answers[:2]
    # Now the clue chosen for `a` gives away `b`, hidden across a word break.
    leaky = [
        c.model_copy(update={"clues": {**c.clues, first.levels[a]: f"x {b[:2].lower()} {b[2:]}!"}}) if c.answer == a else c
        for c in candidates
    ]
    plan = choose_puzzle(layouts, leaky, PlayerModel())
    assert not (a in plan.levels and b in plan.levels and plan.levels[a] == first.levels[a])


def test_a_clue_never_contains_its_own_answer_even_with_an_accent():
    candidates = make_candidates(3)
    layouts = layouts_for(candidates)
    target = next(a for a in choose_puzzle(layouts, candidates, PlayerModel()).layout.answers if "E" in a)
    leaky = {"easy": f"x {target.replace('E', 'é', 1)}", "hard": "2"}
    changed = [c.model_copy(update={"clues": leaky}) if c.answer == target else c for c in candidates]
    only_target = [layout for layout in layouts if target in layout.answers]
    assert choose_puzzle(only_target, changed, PlayerModel()).levels[target] == "hard"


def test_a_candidate_with_one_usable_clue_only_uses_that_one():
    candidates = make_candidates(4, clues={"easy": "1"})
    plan = choose_puzzle(layouts_for(candidates), candidates, PlayerModel())
    assert set(plan.levels.values()) == {"easy"}


def test_the_same_inputs_always_give_the_same_puzzle():
    candidates = make_candidates(5)
    layouts = layouts_for(candidates)
    assert choose_puzzle(layouts, candidates, PlayerModel()) == choose_puzzle(layouts, candidates, PlayerModel())


def test_learning_changes_the_clue_mix_in_the_right_direction():
    candidates = make_candidates(6)
    layouts = layouts_for(candidates, 150)

    def hard_clues(model):
        return sum(level == "hard" for level in choose_puzzle(layouts, candidates, model).levels.values())

    too_easy = PlayerModel().updated(
        [o for b in ("full/easy", "full/hard", "headline/easy/shown", "headline/easy/hidden") for o in teach(b, 30, 0)]
    )
    too_hard = PlayerModel().updated([o for b in ("headline/easy/shown", "headline/easy/hidden") for o in teach(b, 12, 18)])
    assert hard_clues(too_hard) < hard_clues(too_easy)


def test_if_every_word_looks_too_hard_the_run_continues_and_says_so():
    candidates = make_candidates(7)
    hopeless = PlayerModel().updated([o for b in ("full/easy", "full/hard") for o in teach(b, 0, 60)])
    hopeless = hopeless.updated([o for b in ("headline/easy/shown", "headline/easy/hidden") for o in teach(b, 0, 60)])
    assert choose_puzzle(layouts_for(candidates), candidates, hopeless).relaxed


def test_missing_a_topic_is_an_error_not_a_bad_puzzle():
    candidates = make_candidates(8, topics=("sports", "entertainment"))
    with pytest.raises(NoPuzzleError, match="current_affairs"):
        choose_puzzle(layouts_for(candidates), candidates, PlayerModel())


def test_predictions_use_what_was_learned_about_each_kind_of_word():
    candidates = make_candidates(3)
    gap = [
        Observation(persona=p.name, bucket=b, solved=b.endswith("/part")) for b in BUCKETS for p in PERSONAS for _ in range(6)
    ]
    model, by_answer = PlayerModel().updated(gap), {c.answer: c for c in candidates}
    plan = choose_puzzle(layouts_for(candidates), candidates, model)
    for persona in PERSONAS:
        for answer, expected in plan.prediction[persona.name].word_rates.items():
            assert expected == rate(model, persona, by_answer[answer], plan.levels[answer])
    assert any(by_answer[a].part_of_name and level == "easy" for a, level in plan.levels.items())  # or this proves nothing
