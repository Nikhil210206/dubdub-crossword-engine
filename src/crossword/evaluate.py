"""Tests whether the learning helped, and makes the final puzzles. Nothing here changes what was learned.

"Learned" is the creator after its last training round. "Frozen" is the same creator as it was before
round 1. Both choose from the same answers each day, so the news is equally easy or hard for both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from crossword.config import (
    DEV_DATES,
    FINAL_DATES,
    HELDOUT_DATES,
    OUTPUT_DIR,
    RUNS_DIR,
    STATE_DIR,
    SUBMISSION_SEED,
    TRAIN_DATES,
    creator_spec,
)
from crossword.creator.make import Prediction
from crossword.creator.policy import Policy, load_policy, policy_path, untrained_policy
from crossword.llm.client import LLMClient
from crossword.loop import Echo, Played, PlayPuzzle, frozen_player, persona_results, run_round
from crossword.models import Puzzle
from crossword.news.commoncrawl import write_atomically
from crossword.news.corpus import DayNews, day_path, load_day
from crossword.player.fingerprint import player_fingerprint


class EvaluateError(ValueError):
    """The request itself is the problem. The message is meant to be read by the user."""


# --- Folders, days and policies ---


@dataclass(frozen=True)
class Where:
    runs: Path
    state: Path
    outputs: Path
    rounds: int | None  # training rounds that must be finished, or None for whatever practice has done


def where(days: Sequence[date], official: Sequence[date]) -> Where:
    """Practice on development days never touches the official results."""
    if days and set(days) <= set(official):
        return Where(RUNS_DIR, STATE_DIR, OUTPUT_DIR, len(TRAIN_DATES))
    if days and set(days) <= set(DEV_DATES):
        folder = RUNS_DIR / "dev"
        return Where(folder, folder / "train" / "state", folder / "outputs", None)
    raise EvaluateError(f"use days from {', '.join(map(str, official))}, or {DEV_DATES[0]} to {DEV_DATES[-1]} for practice")


def trained_policy(state: Path, rounds: int | None) -> Policy:
    """The last policy, refused if training has not finished or the creator's prompts changed since."""
    if rounds is None:
        done = [int(p.stem.rsplit("_", 1)[1]) for p in state.glob("policy_round_*.json")]
        rounds = max(done, default=0)
    path = policy_path(state, rounds)
    if not rounds or not path.exists():
        raise EvaluateError(f"training has not finished: there is no {path}. Run: python -m crossword train")
    policy = load_policy(path)
    now = untrained_policy("", "").prompt_hashes
    if changed := [name for name, value in now.items() if policy.prompt_hashes.get(name) != value]:
        raise EvaluateError(f"these prompts changed since training, so the results would not be comparable: {', '.join(changed)}")
    return policy


def _load_news(days: Sequence[date]) -> list[DayNews]:
    if missing := [str(d) for d in days if not day_path(d).exists()]:
        raise EvaluateError(f"no news for {', '.join(missing)}. Run: python -m crossword fetch --dates {','.join(missing)}")
    return [load_day(day_path(d)) for d in days]


# --- Playing ---


def compare(
    arms: Mapping[str, Policy], days: Sequence[DayNews], folder: Path, creator: LLMClient, play: PlayPuzzle, echo: Echo
) -> None:
    for news in days:
        for arm, policy in arms.items():
            echo(f"\n{news.news_date}, {arm} creator")
            played = run_round(
                policy, news, SUBMISSION_SEED, f"{folder.name}-{arm}-{news.news_date}", folder / arm / news.news_date, creator, play
            )
            _show(played, echo)


def make_finals(
    policy: Policy,
    days: Sequence[DayNews],
    numbers: Mapping[str, int],
    runs: Path,
    outputs: Path,
    creator: LLMClient,
    play: PlayPuzzle,
    echo: Echo,
) -> None:
    """One puzzle a day with the submission seed. There is no second try to choose from."""
    for news in days:
        name = f"final-{numbers[news.news_date]}"
        echo(f"\n{name}: news of {news.news_date}")
        played = run_round(policy, news, SUBMISSION_SEED, name, runs / name, creator, play)
        write_atomically(outputs / f"{name}.json", (played.puzzle.model_dump_json(indent=2) + "\n").encode())
        _show(played, echo)


def _show(played: Played, echo: Echo) -> None:
    for name, p in persona_results(played).items():
        echo(f"  {name}: expected {p.expected:.1f}, solved {p.solved}{' (in target)' if p.in_target else ''}{', gave up' if p.gave_up else ''}")


def load_played(folder: Path) -> Played:
    """A saved puzzle with its plays. The moves are not needed to score it."""
    puzzle = Puzzle.model_validate_json((folder / "puzzle.json").read_text(encoding="utf-8"))
    prediction = Prediction.model_validate_json((folder / "prediction.json").read_text(encoding="utf-8"))
    return Played(puzzle, prediction, {}, "")


# --- Commands ---


def baseline_command(dates: Sequence[date], echo: Echo) -> None:
    """The training days again, without any learning."""
    place = where(dates, TRAIN_DATES)
    creator = LLMClient(creator_spec())
    frozen = untrained_policy(f"{creator.spec.provider}/{creator.spec.model}", player_fingerprint())
    compare({"frozen": frozen}, _load_news(dates), place.runs / "baseline", creator, frozen_player(), echo)


def evaluate_command(dates: Sequence[date], echo: Echo) -> None:
    final = bool(dates) and set(dates) <= set(FINAL_DATES)
    place = where(dates, FINAL_DATES if final else HELDOUT_DATES)
    if final and (missing := [n for n in _numbers(dates, FINAL_DATES).values() if not (OUTPUT_DIR / "final" / f"final-{n}.json").exists()]):
        raise EvaluateError(f"run `final` first, so the puzzles to submit are made before any comparison (missing: {missing})")
    learned = trained_policy(place.state, place.rounds)
    arms = {"learned": learned, "frozen": untrained_policy(learned.creator, learned.player_fingerprint)}
    compare(arms, _load_news(dates), place.runs / "evaluate", LLMClient(creator_spec()), frozen_player(), echo)


def final_command(dates: Sequence[date], echo: Echo) -> None:
    place = where(dates, FINAL_DATES)
    policy = trained_policy(place.state, place.rounds)
    numbers = _numbers(dates, FINAL_DATES if place.rounds else DEV_DATES)
    out = place.outputs / "final"
    make_finals(policy, _load_news(dates), numbers, place.runs / "final", out, LLMClient(creator_spec()), frozen_player(), echo)
    echo(f"\nSaved in {out}. Check them with: python starter/check_puzzle.py {out}/*.json")


def _numbers(dates: Sequence[date], order: Sequence[date]) -> dict[str, int]:
    return {d.isoformat(): order.index(d) + 1 for d in dates}
