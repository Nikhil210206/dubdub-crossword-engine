"""The training loop: make a puzzle, have the frozen player play it, learn, repeat.

One process runs every round, and nobody steps in between them. Every model reply is saved on
disk, so if a run stops half way, running it again repeats the finished rounds exactly and goes on.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path

from crossword.checker import require_valid
from crossword.config import DEV_DATES, PERSONAS, ROOT, RUNS_DIR, STATE_DIR, SUBMISSION_SEED, TARGET_BAND, TRAIN_DATES, creator_spec
from crossword.creator.candidates import find_candidates
from crossword.creator.make import Prediction, make_puzzle
from crossword.creator.optimise import NoPuzzleError
from crossword.creator.player_model import Observation, brier_score, observations_from
from crossword.creator.policy import Policy, diff, policy_path, save_policy, untrained_policy
from crossword.creator.reflect import ReaderResult, WordResult, reflect, solve_table
from crossword.improvement_log import PersonaResult, RoundRecord, write_log
from crossword.llm.client import LLMClient
from crossword.models import Article, Puzzle
from crossword.news.commoncrawl import write_atomically
from crossword.news.corpus import DayNews, day_path, load_day
from crossword.player.command import save_moves
from crossword.player.fingerprint import player_fingerprint, require_frozen_player
from crossword.player.persona import Move, play_all, player_client

Echo = Callable[[str], None]
Moves = Mapping[str, Sequence[Move]]
PlayPuzzle = Callable[[Puzzle, Sequence[Article]], tuple[Puzzle, dict[str, list[Move]]]]


class TrainError(ValueError):
    """The request itself is the problem. The message is meant to be read by the user."""


# --- One puzzle: make it, publish it, have it played ---


@dataclass(frozen=True)
class Played:
    puzzle: Puzzle
    prediction: Prediction
    moves: Moves
    lessons_withdrawn: str  # why, or empty


def run_round(policy: Policy, news: DayNews, seed: int, puzzle_id: str, folder: Path, creator: LLMClient, play: PlayPuzzle) -> Played:
    """The puzzle and the prediction are on disk before the first move, so neither can be fitted to the result."""
    require_frozen_player()
    found = find_candidates(news, creator)
    make = partial(make_puzzle, news, found.candidates, policy.player_model, creator, seed, puzzle_id)
    withdrawn = ""
    try:
        puzzle, prediction = make(policy.lesson_lines())
    except NoPuzzleError as exc:
        if not policy.lessons:
            raise
        withdrawn = str(exc)
        puzzle, prediction = make(())
    _save(folder / "prediction.json", prediction)
    _save(folder / "puzzle.json", puzzle)
    puzzle, moves = play(puzzle, news.articles)
    require_valid(puzzle.to_json_dict())
    _save(folder / "puzzle.json", puzzle)
    save_moves(folder / "puzzle.json", moves)
    return Played(puzzle, prediction, moves, withdrawn)


def frozen_player() -> PlayPuzzle:
    """All three readers, each starting from scratch on every puzzle."""
    client = player_client()
    return lambda puzzle, articles: play_all(puzzle, articles, client)


def _save(path: Path, item: Puzzle | Prediction) -> None:
    write_atomically(path, (item.model_dump_json(indent=1) + "\n").encode())


def observations(played: Played) -> list[Observation]:
    """Every attempted word, in the form the player model learns from."""
    notes = played.prediction.words
    words = {w.id: (w.topic, notes[w.id].level, notes[w.id].in_headline, notes[w.id].part_of_name) for w in played.puzzle.words}
    answers = {w.id: w.answer for w in played.puzzle.words}
    return [o for play in played.puzzle.plays for o in observations_from(play, words, answers)]


def word_results(played: Played) -> list[WordResult]:
    made = {name: {m.word: m for m in moves} for name, moves in played.moves.items()}
    results = []
    for w in played.puzzle.words:
        note, readers = played.prediction.words[w.id], {}
        for persona in PERSONAS:
            expected, move = played.prediction.personas[persona.name].word_rates[w.answer], made[persona.name].get(w.id)
            if move is None:
                readers[persona.name] = ReaderResult(expected=expected, result="not reached")
            else:
                result = "solved" if move.correct else "missed"
                readers[persona.name] = ReaderResult(expected=expected, result=result, guess=move.guess, rejected=move.rejected)
        results.append(
            WordResult(
                id=w.id, answer=w.answer, topic=w.topic, level=note.level, in_headline=note.in_headline, part_of_name=note.part_of_name,
                clue=w.clue, headline=w.source.title, readers=readers,
            )
        )  # fmt: skip
    return results


def persona_results(played: Played) -> dict[str, PersonaResult]:
    low, high = TARGET_BAND
    return {
        play.persona: PersonaResult(
            expected=played.prediction.personas[play.persona].expected_solved,
            chance_in_target=played.prediction.personas[play.persona].p_in_band,
            solved=play.words_solved,
            in_target=low <= play.words_solved <= high,
            gave_up=play.gave_up,
        )
        for play in played.puzzle.plays
    }


# --- The rounds ---


@dataclass(frozen=True)
class Places:
    state: Path
    rounds: Path
    log: Path


def places_for(days: Sequence[date]) -> Places:
    """Practice runs on development days never touch the official results."""
    if tuple(days) == TRAIN_DATES:
        return Places(STATE_DIR, RUNS_DIR / "train", ROOT)
    if days and set(days) <= set(DEV_DATES):
        folder = RUNS_DIR / "dev" / "train"
        return Places(folder / "state", folder, folder)
    raise TrainError(
        f"training uses exactly {', '.join(map(str, TRAIN_DATES))}, or any of {DEV_DATES[0]} to {DEV_DATES[-1]} for practice"
    )


def train(days: Sequence[DayNews], places: Places, creator: LLMClient, play: PlayPuzzle, echo: Echo) -> list[RoundRecord]:
    name = f"{creator.spec.provider}/{creator.spec.model}"
    untrained = policy = untrained_policy(name, player_fingerprint())
    save_policy(policy, places.state)
    records: list[RoundRecord] = []
    for number, news in enumerate(days, start=1):
        echo(f"\nRound {number} of {len(days)}: news of {news.news_date}")
        puzzle_id = f"train-{number}-{news.news_date}"
        played = run_round(policy, news, SUBMISSION_SEED, puzzle_id, places.rounds / f"round-{number}", creator, play)
        record, policy = learn(policy, untrained, number, played, [r.solved_by_kind for r in records], creator)
        save_policy(policy, places.state)
        records.append(record)
        write_log(records, places.log)
        echo(describe(record))
    return records


def learn(
    policy: Policy, untrained: Policy, number: int, played: Played, history: Sequence[dict], creator: LLMClient
) -> tuple[RoundRecord, Policy]:
    """Turns one played puzzle into the next policy. The results update the solve rates, then the lessons are edited."""
    seen, words = observations(played), word_results(played)
    table = solve_table(seen)
    used = policy.model_copy(update={"lessons": []}) if played.lessons_withdrawn else policy
    lessons = reflect(used, number, words, [*history, table], creator)
    new = policy.model_copy(
        update={
            "round": number,
            "learned_from": played.puzzle.news_date,
            "player_model": policy.player_model.updated(seen),
            "lessons": lessons.lessons,
        }
    )
    personas = persona_results(played)
    record = RoundRecord(
        round=number,
        news_date=played.puzzle.news_date,
        puzzle_id=played.puzzle.puzzle_id,
        personas=personas,
        in_target=sum(p.in_target for p in personas.values()),
        average_miss=sum(abs(p.expected - p.solved) for p in personas.values()) / len(personas),
        error=brier_score(policy.player_model, seen),
        error_untrained=brier_score(untrained.player_model, seen),
        words=words,
        solved_by_kind=table,
        rule_relaxed=played.prediction.relaxed,
        swapped_out=played.prediction.swapped_out,
        lessons_withdrawn=played.lessons_withdrawn,
        what_happened=lessons.what_happened,
        changes=diff(policy, new),
        refused_edits=lessons.refused,
        creator=policy.creator,
        player_fingerprint=policy.player_fingerprint,
    )
    return record, new


def describe(r: RoundRecord) -> str:
    lines = [
        f"  {name}: expected {p.expected:.1f}, solved {p.solved}{' (in target)' if p.in_target else ''}{', gave up' if p.gave_up else ''}"
        for name, p in r.personas.items()
    ]
    lines.append(f"  prediction error {r.error:.3f}, untrained {r.error_untrained:.3f} on the same words")
    lines += [f"  new lesson {x.id}: {x.line()}" for x in r.changes.added]
    lines += [f"  changed lesson {x.id}: {x.after}" for x in r.changes.changed]
    lines += [f"  removed lesson {x.id}" for x in r.changes.removed]
    return "\n".join(lines)


def train_command(dates: Sequence[date], again: bool, echo: Echo) -> None:
    places = places_for(dates)
    if policy_path(places.state, len(dates)).exists() and not again:
        raise TrainError(f"this run is already finished (see {places.log / 'improvement_log.md'}). Add --again to replace it")
    if missing := [str(d) for d in dates if not day_path(d).exists()]:
        raise TrainError(f"no news for {', '.join(missing)}. Run: python -m crossword fetch --dates {','.join(missing)}")
    days = [load_day(day_path(d)) for d in dates]
    for old in places.state.glob("policy_round_*.json"):  # a shorter run must not leave a longer one's files behind
        old.unlink()
    records = train(days, places, LLMClient(creator_spec()), frozen_player(), echo)
    hits = sum(r.in_target for r in records)
    echo(f"\nFinished {len(records)} rounds: {hits} of {len(records) * len(PERSONAS)} plays in target. Log: {places.log / 'improvement_log.md'}")
