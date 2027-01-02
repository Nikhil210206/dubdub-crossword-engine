"""The `create` command: one puzzle for a development day, from the untrained creator."""

from __future__ import annotations

from collections.abc import Callable

from crossword.config import DEV_DATES, RUNS_DIR, creator_spec
from crossword.creator.candidates import find_candidates
from crossword.creator.make import Prediction, make_puzzle
from crossword.creator.player_model import PlayerModel
from crossword.llm.client import LLMClient
from crossword.models import Puzzle
from crossword.news.corpus import day_path, load_day


class CreateError(ValueError):
    """The request itself is the problem. The message is meant to be read by the user."""


def describe(puzzle: Puzzle, prediction: Prediction) -> str:
    lines = [" ".join(row).replace("#", ".") for row in puzzle.grid] + [""]
    for w in puzzle.words:
        note = prediction.words[w.id]
        shown = "headline" if note.in_headline else "text only"
        lines.append(f"{w.id:>3} {w.answer:<10} {w.topic[:13]:<14} {note.level}/{shown:<10} {w.clue}")
    for name, p in prediction.personas.items():
        lines.append(f"{name}: expects {p.expected_solved:.1f} solved, {p.p_in_band:.0%} chance of 5 or 6")
    return "\n".join(lines)


def create_dev_puzzle(date: str, seed: int, echo: Callable[[str], None]) -> None:
    if date not in {d.isoformat() for d in DEV_DATES}:
        # Trying things out on training or final days would be tuning on them.
        raise CreateError(f"{date} is not a development day ({DEV_DATES[0]} to {DEV_DATES[-1]})")
    path = day_path(date)
    if not path.exists():
        raise CreateError(f"no news for {date}. Run: python -m crossword fetch --dates {date}")
    news, client = load_day(path), LLMClient(creator_spec())
    found = find_candidates(news, client)
    echo(f"{len(found.candidates)} answers found, {len(found.dropped)} dropped: {found.dropped}")
    puzzle, prediction = make_puzzle(news, found.candidates, PlayerModel(), client, seed, f"dev-{date}-{seed}")
    folder = RUNS_DIR / "dev" / f"{date}-seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prediction.json").write_text(prediction.model_dump_json(indent=1) + "\n", encoding="utf-8")
    (folder / "puzzle.json").write_text(puzzle.model_dump_json(indent=1) + "\n", encoding="utf-8")
    echo(describe(puzzle, prediction))
    if prediction.swapped_out:
        echo(f"Swapped out for lack of a working clue: {prediction.swapped_out}")
    echo(f"Passed the official checker. Saved in {folder}")
