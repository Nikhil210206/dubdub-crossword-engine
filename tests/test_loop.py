"""The training loop from end to end, with canned model replies and scripted readers."""

from __future__ import annotations

import json

import pytest
from test_creator import clue_every_word, day, fewer_layouts, sheet  # noqa: F401  (fixtures)
from test_reflect import edit
from typer.testing import CliRunner

from crossword import loop
from crossword.checker import check_errors
from crossword.cli import app
from crossword.config import DEV_DATES, PERSONAS, TRAIN_DATES, creator_spec
from crossword.creator.candidates import Found
from crossword.creator.clues import ClueSheet
from crossword.creator.policy import load_policy
from crossword.creator.reflect import Reflection
from crossword.llm.client import LLMError
from crossword.loop import Places, TrainError, places_for, train
from crossword.news.corpus import DayNews
from crossword.player.engine import Game
from crossword.player.persona import Move


class Creator:
    """Writes a usable clue for every word, and adds one lesson after each round."""

    spec = creator_spec()

    def __init__(self, clues=clue_every_word, edits=lambda n: [edit(text=f"Lesson number {n} about clue writing")]):
        self.clues, self.edits = clues, edits
        self.clue_prompts: list[str] = []
        self.reflections: list[str] = []

    def variant(self, **options):
        return self

    def ask(self, messages, output):
        prompt = messages[0]["content"]
        if output is ClueSheet:
            self.clue_prompts.append(prompt)
            return ClueSheet.model_validate(self.clues(prompt))
        assert output is Reflection
        self.reflections.append(prompt)
        return Reflection.model_validate({"what_happened": "As expected.", "edits": self.edits(len(self.reflections))})


def readers(solves):
    """Plays by the real rules. `solves(persona, word)` decides which words are solved."""

    def play(puzzle, articles):
        plays, moves = [], {}
        for persona in PERSONAS:
            game, made = Game(puzzle.words, persona.miss_limit), []
            for word in puzzle.words:
                if game.finished:
                    break
                guess = word.answer if solves(persona, word) else "WRONG"
                correct = game.attempt(word.id, guess)
                made.append(
                    Move(word=word.id, pattern="_" * len(word.answer), clue=word.clue, guess=guess, correct=correct, confidence=50,
                         rejected=[], miss_streak=game.miss_streak, prompt_hash="x", seconds=1.0)
                )
            plays.append(game.play(persona.name))
            moves[persona.name] = made
        return puzzle.model_copy(update={"plays": plays}), moves

    return play


FANS_ONLY = readers(lambda persona, word: word.topic == persona.topic)
EVERYTHING = readers(lambda persona, word: True)


@pytest.fixture
def days(day, monkeypatch) -> list[DayNews]:  # noqa: F811
    """The same small corpus under several dates, with its answers already found."""
    news, candidates = day
    monkeypatch.setattr(loop, "find_candidates", lambda news, client: Found(candidates, {}))
    dated = []
    for date in ("2026-12-18", "2026-12-19", "2026-12-20"):
        dated.append(DayNews(news_date=date, articles=[a.model_copy(update={"published_date": date}) for a in news.articles]))
    return dated


def places(folder) -> Places:
    return Places(state=folder / "state", rounds=folder / "rounds", log=folder)


def go(days, folder, creator=None, play=FANS_ONLY):
    return train(days, places(folder), creator or Creator(), play, lambda text: None)


def files(folder) -> dict[str, str]:
    return {str(p.relative_to(folder)): p.read_text() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_every_round_saves_its_puzzle_policy_and_log(days, tmp_path):
    records = go(days, tmp_path)
    assert [r.round for r in records] == [1, 2, 3] and [r.news_date for r in records] == [d.news_date for d in days]
    saved = files(tmp_path)
    assert {f"state/policy_round_{n}.json" for n in range(4)} <= set(saved)
    for n in (1, 2, 3):
        puzzle = json.loads(saved[f"rounds/round-{n}/puzzle.json"])
        assert check_errors(puzzle) == [] and any(p["attempts"] for p in puzzle["plays"])
    assert len(saved["improvement_log.jsonl"].splitlines()) == 3 and "## Round 3" in saved["improvement_log.md"]


def test_a_lesson_from_round_one_reaches_the_clues_of_round_two(days, tmp_path):
    creator = Creator()
    go(days, tmp_path, creator)
    assert "Lessons from" not in creator.clue_prompts[0]
    assert "EASY clues: Lesson number 1 about clue writing" in creator.clue_prompts[1]
    assert "Lesson number 2 about" in creator.clue_prompts[2]


def test_it_learns_from_attempted_words_only(days, tmp_path):
    nobody = readers(lambda persona, word: False)
    go(days[:1], tmp_path, play=nobody)
    counts = json.loads((tmp_path / "state" / "policy_round_1.json").read_text())["player_model"]["counts"]
    reached = {who: sum(c["solved"] + c["missed"] for c in buckets.values()) for who, buckets in counts.items()}
    assert reached == {p.name: p.miss_limit for p in PERSONAS}


def test_results_change_the_next_prediction(days, tmp_path):
    first, second, _ = go(days, tmp_path, play=EVERYTHING)
    assert all(p.solved == 8 and not p.in_target for p in first.personas.values()) and first.in_target == 0
    assert first.error == first.error_untrained and second.error != second.error_untrained
    assert sum(w.level == "hard" for w in second.words) >= sum(w.level == "hard" for w in first.words)
    assert first.changes.rates and all(r.after > r.before for r in first.changes.rates)


def test_it_learns_that_readers_miss_parts_of_names(days, tmp_path, monkeypatch):
    """Practice runs showed this is what readers miss most, and the first version could not see it."""
    half = [c.model_copy(update={"part_of_name": i % 2 == 0}) for i, c in enumerate(loop.find_candidates(None, None).candidates)]
    monkeypatch.setattr(loop, "find_candidates", lambda news, client: Found(half, {}))
    parts, creator = {c.answer for c in half if c.part_of_name}, Creator()
    records = go(days, tmp_path, creator, readers(lambda persona, word: word.answer not in parts))
    assert all(w.part_of_name == (w.answer in parts) for r in records for w in r.words)
    believes = load_policy(tmp_path / "state" / "policy_round_3.json").player_model
    for bucket in ("full/easy", "headline/easy/shown"):
        assert believes.rate("sports_fan", f"{bucket}/part") < believes.rate("sports_fan", bucket)
    assert records[2].error < records[2].error_untrained
    assert "part of a longer name" in creator.reflections[0] and "a whole answer" in creator.reflections[0]


def test_the_prediction_is_saved_before_anyone_plays(days, tmp_path):
    def check(puzzle, articles):
        folder = tmp_path / "rounds" / "round-1"
        assert json.loads((folder / "prediction.json").read_text())["puzzle_id"] == puzzle.puzzle_id
        assert json.loads((folder / "puzzle.json").read_text())["plays"][0]["attempts"] == []
        return FANS_ONLY(puzzle, articles)

    go(days[:1], tmp_path, play=check)


def test_a_run_killed_half_way_gives_the_same_files_when_run_again(days, tmp_path):
    go(days, tmp_path / "whole")
    rounds = []

    def dies_in_round_three(puzzle, articles):
        rounds.append(1)
        if len(rounds) == 3:
            raise LLMError("the power went out")
        return FANS_ONLY(puzzle, articles)

    with pytest.raises(LLMError):
        go(days, tmp_path / "killed", play=dies_in_round_three)
    assert len((tmp_path / "killed" / "improvement_log.jsonl").read_text().splitlines()) == 2
    go(days, tmp_path / "killed")
    assert files(tmp_path / "killed") == files(tmp_path / "whole")


def test_lessons_that_make_a_puzzle_impossible_are_withdrawn(days, tmp_path):
    def fussy(prompt):
        return sheet() if "Lessons from" in prompt else clue_every_word(prompt)

    creator = Creator(clues=fussy, edits=lambda n: [edit(text="This lesson breaks every clue")] if n == 1 else [])
    _, second, third = go(days, tmp_path, creator)
    assert "working clue" in second.lessons_withdrawn and not third.lessons_withdrawn
    assert [x.text for x in second.changes.removed] == ["This lesson breaks every clue"]
    assert "withdrawn" in (tmp_path / "improvement_log.md").read_text()


def test_the_log_shows_give_ups_guesses_and_changes(days, tmp_path):
    go(days[:1], tmp_path, play=readers(lambda persona, word: False))
    text = (tmp_path / "improvement_log.md").read_text()
    assert "gave up" in text and "WRONG" in text and "not reached" in text
    assert "Lesson number 1 about clue writing" in text and "→" in text
    record = json.loads((tmp_path / "improvement_log.jsonl").read_text())
    assert record["personas"]["sports_fan"] == record["personas"]["sports_fan"] | {"solved": 0, "gave_up": True, "in_target": False}


def test_the_player_is_checked_for_changes_every_round(days, tmp_path, monkeypatch):
    def changed():
        raise RuntimeError("the player changed")

    monkeypatch.setattr(loop, "require_frozen_player", changed)
    with pytest.raises(RuntimeError, match="player changed"):
        go(days, tmp_path)


# --- Which days may be used ---


def test_training_days_use_the_official_folders_and_dev_days_do_not():
    official, practice = places_for(TRAIN_DATES), places_for(DEV_DATES[:2])
    assert official.state.name == "state" and official.log == official.state.parent
    assert "dev" in practice.state.parts and "dev" in practice.log.parts and "dev" in practice.rounds.parts


@pytest.mark.parametrize("dates", ["2026-12-22", "2026-12-21,2026-12-22", "2026-12-28..2026-12-30", "2026-12-31,2027-01-01,2027-01-02"])
def test_train_refuses_any_other_days(dates):
    result = CliRunner().invoke(app, ["train", "--dates", dates])
    assert result.exit_code == 1 and "Cannot train" in result.output


def test_a_finished_run_is_not_overwritten_by_accident(days, tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "places_for", lambda dates: places(tmp_path))
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "policy_round_2.json").write_text("{}")
    with pytest.raises(TrainError, match="--again"):
        loop.train_command(DEV_DATES[:2], False, lambda text: None)


def test_every_day_must_have_news_before_round_one(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "places_for", lambda dates: places(tmp_path))
    monkeypatch.setattr(loop, "day_path", lambda day: tmp_path / f"{day}.json")
    with pytest.raises(TrainError, match="no news for 2026-12-18, 2026-12-19"):
        loop.train_command(DEV_DATES[:2], False, lambda text: None)


# --- The numbers in a record ---


def test_the_record_measures_target_and_gap_correctly(days, tmp_path):
    def first_n(n):
        return readers(lambda persona, word, left=[]: word.topic == persona.topic or len(word.answer) >= n)

    for number, play in enumerate([FANS_ONLY, EVERYTHING, first_n(6), first_n(7), first_n(8)]):
        record = go(days[:1], tmp_path / str(number), play=play)[0]
        for p in record.personas.values():
            assert p.in_target == (p.solved in (5, 6))
        gaps = [abs(p.expected - p.solved) for p in record.personas.values()]
        assert record.average_miss == pytest.approx(sum(gaps) / 3) and record.average_miss > 0


@pytest.mark.parametrize("solved, hit", [(4, False), (5, True), (6, True), (7, False)])
def test_the_target_is_five_or_six(days, tmp_path, solved, hit):
    def some(persona, word):
        done[persona.name] = done.get(persona.name, 0) + 1
        return done[persona.name] % 8 in (1, 2, 3, 4, 5, 6, 7)[:solved]

    done: dict[str, int] = {}
    record = go(days[:1], tmp_path, play=readers(some))[0]
    assert {(p.solved, p.in_target) for p in record.personas.values()} == {(solved, hit)}


def test_reflection_sees_every_round_so_far_and_every_rejected_guess(days, tmp_path):
    def play(puzzle, articles):
        puzzle, moves = FANS_ONLY(puzzle, articles)
        return puzzle, {who: [m.model_copy(update={"rejected": ["TOOLONGGUESS"]}) for m in made] for who, made in moves.items()}

    creator = Creator()
    go(days, tmp_path, creator, play)
    assert "TOOLONGGUESS did not fit" in creator.reflections[0]
    assert "\nRound 1: " in creator.reflections[0] and "\nRound 2: " not in creator.reflections[0]
    assert all(f"\nRound {n}: " in creator.reflections[2] for n in (1, 2, 3))


def test_the_log_shows_rates_before_then_after(days, tmp_path):
    go(days[:1], tmp_path, Creator(edits=lambda n: []), EVERYTHING)
    text = (tmp_path / "improvement_log.md").read_text()
    assert "85% → 9" in text and "- No change to the lessons" in text
