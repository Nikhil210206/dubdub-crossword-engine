"""Learned against frozen, the final puzzles, and the report. Canned model replies and scripted readers."""

from __future__ import annotations

import json
from datetime import date

import pytest
from test_creator import day, fewer_layouts  # noqa: F401  (fixtures)
from test_loop import EVERYTHING, FANS_ONLY, Creator, days, files, go  # noqa: F401  (fixtures)

from crossword import evaluate
from crossword.checker import check_errors
from crossword.config import DEV_DATES, FINAL_DATES, HELDOUT_DATES, TRAIN_DATES
from crossword.creator.policy import load_policy, save_policy, untrained_policy
from crossword.evaluate import EvaluateError, compare, load_played, make_finals, trained_policy, where
from crossword.report import build_report


@pytest.fixture
def trained(days, tmp_path):  # noqa: F811
    """A finished practice run, laid out like the official folders."""
    train_on(days, tmp_path)
    return tmp_path


def train_on(days, folder, play=EVERYTHING):  # noqa: F811
    from crossword.loop import Places, train

    train(days[:2], Places(folder / "state", folder / "runs" / "train", folder), Creator(), play, lambda text: None)


def test_both_creators_play_every_day_from_the_same_answers(days, trained):  # noqa: F811
    arms = {"learned": load_policy(trained / "state" / "policy_round_2.json"), "frozen": untrained_policy("x", "y")}
    creator = Creator()
    compare(arms, days, trained / "runs" / "evaluate", creator, FANS_ONLY, lambda text: None)
    for arm in arms:
        for news in days:
            played = load_played(trained / "runs" / "evaluate" / arm / news.news_date)
            assert check_errors(played.puzzle.to_json_dict()) == [] and played.puzzle.news_date == news.news_date
    with_lessons = ["Lessons from" in p for p in creator.clue_prompts]
    assert any(with_lessons) and not all(with_lessons)


def test_comparing_never_changes_the_policy(days, trained):  # noqa: F811
    before = files(trained / "state")
    policy = load_policy(trained / "state" / "policy_round_2.json")
    compare({"learned": policy}, days[:1], trained / "runs" / "evaluate", Creator(), EVERYTHING, lambda text: None)
    assert files(trained / "state") == before


def test_final_files_are_numbered_by_date_and_pass_the_checker(days, trained):  # noqa: F811
    policy = load_policy(trained / "state" / "policy_round_2.json")
    numbers = {d.news_date: n for n, d in enumerate(days, start=1)}
    out = trained / "outputs" / "final"
    make_finals(policy, [days[2], days[0]], numbers, trained / "runs" / "final", out, Creator(), FANS_ONLY, lambda text: None)
    assert sorted(p.name for p in out.iterdir()) == ["final-1.json", "final-3.json"]
    third = json.loads((out / "final-3.json").read_text())
    assert third["news_date"] == days[2].news_date and third["puzzle_id"] == "final-3" and check_errors(third) == []
    assert any(p["attempts"] for p in third["plays"])
    assert (trained / "runs" / "final" / "final-3" / "prediction.json").exists()


# --- Which days and which policy ---


def test_official_and_practice_runs_are_kept_apart():
    assert where(HELDOUT_DATES, HELDOUT_DATES).runs.name == "runs"
    assert "dev" in where(DEV_DATES[:1], HELDOUT_DATES).runs.parts and "dev" in where(DEV_DATES[:1], FINAL_DATES).outputs.parts
    for wrong in (TRAIN_DATES, (DEV_DATES[0], HELDOUT_DATES[0]), (date(2026, 11, 1),), ()):
        with pytest.raises(EvaluateError):
            where(wrong, HELDOUT_DATES)


def test_a_policy_is_only_used_once_training_is_finished(tmp_path):
    with pytest.raises(EvaluateError, match="train"):
        trained_policy(tmp_path, 5)
    for n in (0, 4):
        save_policy(untrained_policy("a", "b").model_copy(update={"round": n}), tmp_path)
    with pytest.raises(EvaluateError, match="train"):
        trained_policy(tmp_path, 5)
    assert trained_policy(tmp_path, None).round == 4


def test_a_policy_is_refused_if_the_prompts_changed_since_training(tmp_path):
    old = untrained_policy("a", "b")
    save_policy(old.model_copy(update={"round": 5, "prompt_hashes": old.prompt_hashes | {"clues": "different"}}), tmp_path)
    with pytest.raises(EvaluateError, match="clues"):
        trained_policy(tmp_path, 5)


def test_final_days_are_compared_only_after_the_submitted_puzzles_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUTPUT_DIR", tmp_path)
    with pytest.raises(EvaluateError, match="final"):
        evaluate.evaluate_command(FINAL_DATES, lambda text: None)


# --- The report ---


def test_the_report_compares_both_creators_on_the_same_words(days, trained):  # noqa: F811
    runs = trained / "runs"
    arms = {"learned": load_policy(trained / "state" / "policy_round_2.json"), "frozen": untrained_policy("x", "y")}
    compare({"frozen": arms["frozen"]}, days[:2], runs / "baseline", Creator(), EVERYTHING, lambda text: None)
    compare(arms, days[2:], runs / "evaluate", Creator(), EVERYTHING, lambda text: None)
    text = build_report(trained, runs, trained / "state")
    assert "Training days" in text and "Held-out days" in text and "learned" in text and "frozen" in text
    assert "0 of 3" in text  # everybody solved all 8, so nobody is in target
    untrained, learned = (float(x) for x in text.split("Untrained beliefs: ")[1].split("\n")[0].split(", after training: "))
    assert learned < untrained  # the readers solve everything, and the trained model knows it
    assert "Lesson number 2 about clue writing" in text


def test_the_report_says_what_has_not_been_run(tmp_path):
    text = build_report(tmp_path, tmp_path / "runs", tmp_path / "state")
    assert text.count("Not run yet") >= 3


def practice(monkeypatch, tmp_path, days, creator):  # noqa: F811
    """Runs the real commands on development days, with fake models."""
    from crossword import loop

    monkeypatch.setattr(loop, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "_load_news", lambda dates: [d for d in days if d.news_date in {str(x) for x in dates}])
    monkeypatch.setattr(evaluate, "LLMClient", lambda spec: creator)
    monkeypatch.setattr(evaluate, "frozen_player", lambda: FANS_ONLY)


def test_the_final_command_numbers_files_by_the_calendar(days, tmp_path, monkeypatch):  # noqa: F811
    practice(monkeypatch, tmp_path, days, Creator())
    save_policy(untrained_policy("x", "y").model_copy(update={"round": 2}), tmp_path / "dev" / "train" / "state")
    evaluate.final_command([DEV_DATES[2]], lambda text: None)  # only the third day, as on the last evening
    out = tmp_path / "dev" / "outputs" / "final"
    assert [p.name for p in out.iterdir()] == ["final-3.json"]
    assert load_played(tmp_path / "dev" / "final" / "final-3").prediction.seed == 0  # never a better-looking seed


def test_the_final_command_wants_all_five_rounds(days, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(evaluate, "STATE_DIR", tmp_path)
    save_policy(untrained_policy("x", "y").model_copy(update={"round": 4}), tmp_path)
    with pytest.raises(EvaluateError, match="policy_round_5"):
        evaluate.final_command(FINAL_DATES[:1], lambda text: None)


@pytest.mark.parametrize("solved, away", [(3, 2), (4, 1), (5, 0), (6, 0), (7, 1), (8, 2)])
def test_distance_from_the_target(solved, away):
    from crossword.report import _distance

    assert _distance(solved) == away


def test_the_report_keeps_final_days_apart_and_skips_unfinished_ones(days, trained):  # noqa: F811
    runs, frozen = trained / "runs", untrained_policy("x", "y")
    learned = load_policy(trained / "state" / "policy_round_2.json")
    final = [d.model_copy(update={"news_date": "2026-12-31", "articles": [a.model_copy(update={"published_date": "2026-12-31"}) for a in d.articles]}) for d in days[:1]]
    compare({"learned": learned, "frozen": frozen}, [*days[:1], *final], runs / "evaluate", Creator(), EVERYTHING, lambda text: None)
    compare({"learned": learned}, days[1:2], runs / "evaluate", Creator(), EVERYTHING, lambda text: None)  # frozen has not played this day

    def crash(puzzle, articles):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        compare({"frozen": frozen}, days[2:3], runs / "evaluate", Creator(), crash, lambda text: None)
    text = build_report(trained, runs, trained / "state")
    heldout, finals = text.split("## Held-out days")[1].split("## Final days")
    finals = finals.split("## Does it")[0]
    assert days[0].news_date in heldout and "2026-12-31" not in heldout and days[1].news_date not in heldout
    assert "2026-12-31" in finals and days[0].news_date not in finals
    assert days[2].news_date not in text.split("## Held-out days")[1]
