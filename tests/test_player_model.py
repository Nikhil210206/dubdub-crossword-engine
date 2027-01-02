"""The creator's beliefs about solve rates, and how play results change them."""

from __future__ import annotations

import random

import pytest

from crossword.config import PERSONAS, PRIOR_SOLVE_RATE
from crossword.creator.player_model import BUCKETS, Observation, PlayerModel, brier_score, bucket_for, observations_from
from crossword.models import Attempt, Play

SPORTS, ENTERTAINMENT, CURRENT = PERSONAS


def seen(persona, bucket, solved, missed):
    return [Observation(persona=persona.name, bucket=bucket, solved=i < solved) for i in range(solved + missed)]


def test_every_bucket_starts_at_the_agreed_rate():
    model = PlayerModel()
    whole = [b for b in BUCKETS if not b.endswith("/part")]
    for persona in PERSONAS:
        assert [model.rate(persona.name, b) for b in whole] == pytest.approx(list(PRIOR_SOLVE_RATE.values()))


def test_an_untrained_creator_treats_part_of_a_name_like_any_other_answer():
    parts = [b for b in BUCKETS if b.endswith("/part")]
    assert len(parts) == 3
    for b in parts:
        assert PlayerModel().rate("sports_fan", b) == PlayerModel().rate("sports_fan", b.removesuffix("/part"))


def test_it_can_learn_that_part_of_a_name_is_harder():
    model = PlayerModel().updated(seen(SPORTS, "headline/easy/shown/part", 1, 7) + seen(SPORTS, "headline/easy/shown", 7, 1))
    assert model.rate("sports_fan", "headline/easy/shown/part") < 0.4 < 0.8 < model.rate("sports_fan", "headline/easy/shown")


@pytest.mark.parametrize(
    "topic, level, in_headline, part_of_name, expected",
    [
        ("sports", "easy", True, False, "full/easy"),
        ("sports", "easy", False, False, "full/easy"),  # the headline adds nothing for someone who read it all
        ("sports", "easy", True, True, "full/easy/part"),
        ("sports", "hard", True, True, "full/hard"),  # too few hard clues to split
        ("entertainment", "easy", True, False, "headline/easy/shown"),
        ("entertainment", "easy", True, True, "headline/easy/shown/part"),
        ("entertainment", "hard", False, True, "headline/hard/hidden"),
        ("other", "easy", False, False, "headline/easy/hidden"),  # nobody reads "other" in full
    ],
)
def test_bucket_for_a_sports_fan(topic, level, in_headline, part_of_name, expected):
    assert bucket_for(SPORTS, topic, level, in_headline, part_of_name) == expected


def test_own_results_count_in_full_and_other_personas_count_half():
    model = PlayerModel().updated(seen(SPORTS, "full/hard", 1, 3) + seen(CURRENT, "full/hard", 2, 2))
    # start 0.65 with weight 4; own 1 of 4; others 2 of 4 at half weight
    assert model.rate("sports_fan", "full/hard") == pytest.approx((0.65 * 4 + 1 + 0.5 * 2) / (4 + 4 + 0.5 * 4))
    assert model.rate("current_affairs_fan", "full/hard") == pytest.approx((0.65 * 4 + 2 + 0.5 * 1) / (4 + 4 + 0.5 * 4))
    assert model.rate("entertainment_fan", "full/hard") == pytest.approx((0.65 * 4 + 0.5 * 3) / (4 + 0.5 * 8))
    assert model.rate("sports_fan", "full/easy") == pytest.approx(0.85)  # other buckets do not move


def test_updating_never_changes_the_original_model():
    start = PlayerModel()
    start.updated(seen(SPORTS, "full/easy", 0, 5))
    assert start == PlayerModel() and start.rate("sports_fan", "full/easy") == pytest.approx(0.85)


def test_words_never_attempted_after_a_give_up_are_left_out():
    words = {"1A": ("sports", "easy", True, True), "2D": ("other", "hard", False, False), "3A": ("sports", "hard", False, False)}
    play = Play(
        persona="sports_fan",
        attempts=[Attempt(word="1A", guess="GOAL"), Attempt(word="2D", guess="")],
        gave_up=True,
        words_solved=1,
    )
    found = observations_from(play, words, answers={"1A": "GOAL", "2D": "OWLS", "3A": "CATCH"})
    assert found == [
        Observation(persona="sports_fan", bucket="full/easy/part", solved=True),
        Observation(persona="sports_fan", bucket="headline/hard/hidden", solved=False),
    ]


def test_the_model_finds_the_true_rate_with_enough_data():
    rng = random.Random(1)
    results = [Observation(persona="sports_fan", bucket="full/hard", solved=rng.random() < 0.2) for _ in range(3000)]
    assert PlayerModel().updated(results).rate("sports_fan", "full/hard") == pytest.approx(0.2, abs=0.03)


def test_rates_are_never_exactly_zero_or_one():
    model = PlayerModel().updated(seen(SPORTS, "full/easy", 500, 0) + seen(SPORTS, "full/hard", 0, 500))
    assert 0 < model.rate("sports_fan", "full/hard") < model.rate("sports_fan", "full/easy") < 1


def test_saving_and_loading_keeps_everything():
    model = PlayerModel().updated(seen(ENTERTAINMENT, "headline/easy/shown", 3, 1))
    assert PlayerModel.model_validate_json(model.model_dump_json()) == model


def test_unknown_personas_and_buckets_are_refused():
    with pytest.raises(ValueError):
        Observation(persona="chess_fan", bucket="full/easy", solved=True)
    with pytest.raises(ValueError):
        Observation(persona="sports_fan", bucket="full/medium", solved=True)


def test_brier_score_rewards_better_predictions():
    results = seen(SPORTS, "full/hard", 0, 10)
    start = PlayerModel()
    assert brier_score(start, results) == pytest.approx(0.65**2)
    assert brier_score(start.updated(results), results) < brier_score(start, results)
    with pytest.raises(ValueError):
        brier_score(start, [])
