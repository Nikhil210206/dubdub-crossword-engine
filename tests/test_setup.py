"""Starter files, models, checker gate and date splits."""

from __future__ import annotations

import hashlib

import pytest

from crossword import config
from crossword.checker import STARTER_SHA256, PuzzleRejected, check_errors, require_valid, stub_plays
from crossword.models import Puzzle


@pytest.mark.parametrize("name", sorted(STARTER_SHA256))
def test_starter_files_are_untouched(name):
    assert hashlib.sha256((config.STARTER_DIR / name).read_bytes()).hexdigest() == STARTER_SHA256[name]


def test_sample_round_trips_through_our_models(sample):
    assert Puzzle.model_validate(sample).to_json_dict() == sample


def test_gate_accepts_the_sample_before_and_after_play(sample):
    require_valid(sample)
    require_valid({**sample, "plays": stub_plays()})


def test_gate_rejects_bad_puzzles_without_crashing(sample):
    sample["words"][0]["clue"] = "A trail erased"  # letters-only: "atrailerased" contains TRAILER
    with pytest.raises(PuzzleRejected, match="clue contains the answer"):
        require_valid(sample)
    assert check_errors({"grid": []}) != []
    assert check_errors({}) == ["bad format: KeyError: 'grid'"]


def test_date_splits_never_overlap():
    splits = [config.DEV_DATES, config.TRAIN_DATES, config.HELDOUT_DATES, config.FINAL_DATES]
    days = [d for split in splits for d in split]
    assert len(days) == len(set(days)) == 4 + 5 + 3 + 3
    assert max(config.TRAIN_DATES) < min(config.HELDOUT_DATES) < min(config.FINAL_DATES)


def test_personas_match_the_official_miss_limits():
    from crossword.checker import _official_check

    assert {p.name: p.miss_limit for p in config.PERSONAS} == _official_check().__globals__["LIMIT"]


def test_player_settings_ignore_the_environment(monkeypatch):
    monkeypatch.setenv("CREATOR_MODEL", "something-else")
    assert config.creator_spec().model == "something-else"
    assert config.PLAYER_SPEC.model == "qwen3:8b"
    assert config.PLAYER_SPEC.temperature == 0
    assert config.PLAYER_SPEC.provider != config.creator_spec().provider
