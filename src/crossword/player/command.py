"""The `play` command: load a puzzle and its news, play it, show it, check it, optionally save it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from crossword.checker import require_valid, stub_plays
from crossword.config import PERSONAS, STARTER_DIR, TARGET_BAND, WORDS_PER_PUZZLE
from crossword.models import Play, Puzzle
from crossword.news.corpus import day_path, load_day
from crossword.player.engine import Game, clue_leaks
from crossword.player.fingerprint import require_frozen_player
from crossword.player.persona import Move, PersonaPlayer, player_client

Echo = Callable[[str], None]


class PlayInputError(ValueError):
    pass


def _load(puzzle_path: Path, news_path: Path | None):
    if not puzzle_path.is_file():
        raise PlayInputError(f"no puzzle at {puzzle_path}")
    try:
        raw = json.loads(puzzle_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PlayInputError(f"{puzzle_path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise PlayInputError(f"{puzzle_path} does not hold a puzzle")
    require_valid({**raw, "plays": stub_plays()})  # the gate: nothing invalid is ever played
    try:
        puzzle = Puzzle.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise PlayInputError(f"{puzzle_path}: {'.'.join(map(str, first['loc']))}: {first['msg']}") from exc
    if leaks := clue_leaks(puzzle.words):
        raise PlayInputError("clues give away answers: " + ", ".join(f"{i} contains {answer}" for i, answer in leaks))
    path = news_path or day_path(puzzle.news_date)
    if not path.is_file():
        raise PlayInputError(f"no news at {path}. Run `fetch` for {puzzle.news_date} first, or pass --news")
    try:
        day = load_day(path)
    except ValidationError as exc:
        raise PlayInputError(f"{path} is not a valid news file: {exc.errors()[0]['msg']}") from exc
    if day.news_date != puzzle.news_date:
        raise PlayInputError(f"the puzzle is from {puzzle.news_date} but the news is from {day.news_date}")
    return puzzle, day


def _require_safe_output(out: Path, puzzle_path: Path) -> None:
    # samefile, not string comparison: macOS treats Starter/ and starter/ as the same folder.
    if out.exists() and puzzle_path.exists() and out.samefile(puzzle_path):
        raise PlayInputError("--out must not be the puzzle file itself")
    if any(folder.exists() and folder.samefile(STARTER_DIR) for folder in out.resolve().parents):
        raise PlayInputError("--out must not be inside starter/, which holds the official files")


def describe_move(number: int, move: Move, game: Game) -> str:
    result = "correct" if move.correct else f"miss {move.miss_streak} of {game.miss_limit} in a row"
    retried = f"  (rejected first: {', '.join(g or 'empty' for g in move.rejected)})" if move.rejected else ""
    grid = "\n".join(f"      {row}" for row in game.grid_text().splitlines())
    return (
        f"  {number}. {move.word}  {' '.join(move.pattern)}  {move.clue}\n"
        f"     guess: {move.guess or '(pass)'}  confidence {move.confidence}  {move.seconds:.1f}s  -> {result}{retried}\n{grid}"
    )


def summary(play: Play) -> str:
    low, high = TARGET_BAND
    band = "too hard" if play.words_solved < low else "too easy" if play.words_solved > high else "in the 5-6 target"
    return f"{play.persona}: solved {play.words_solved} of {WORDS_PER_PUZZLE} ({band}){', gave up' if play.gave_up else ''}"


def save_moves(out: Path, moves: dict[str, list[Move]]) -> None:
    """Keeps what the official format has no room for: confidence, and guesses that did not fit.

    Not named .json, so that running the checker on a folder's *.json files sees puzzles only.
    Times are left out: a replay from saved replies takes none, and its file should be identical.
    """
    lines = [
        json.dumps({"persona": name} | m.model_dump(mode="json", exclude={"seconds"}), ensure_ascii=False)
        for name, made in moves.items()
        for m in made
    ]
    out.with_suffix(".moves.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def play_file(
    puzzle_path: Path, names: list[str], news: Path | None, out: Path | None, verbose: bool, live: bool, echo: Echo
) -> None:
    personas = [p for p in PERSONAS if p.name in names]
    if len(personas) != len(names):
        raise PlayInputError(f"unknown persona {names}; choose from {[p.name for p in PERSONAS]} or all")
    if out and len(personas) < len(PERSONAS):
        raise PlayInputError("--out needs all three personas, because the file format does")
    if out:
        _require_safe_output(out, puzzle_path)
    require_frozen_player()
    puzzle, day = _load(puzzle_path, news)
    client = player_client(use_cache=not live)

    plays, moves = [], {}
    for persona in personas:
        echo(f"\n{persona.name} (stops after {persona.miss_limit} misses in a row)")
        show = lambda move, game: echo(describe_move(len(game.attempts), move, game)) if verbose else None
        play, moves[persona.name] = PersonaPlayer(persona, client).play(puzzle.words, day.articles, show)
        plays.append(play)
        echo(f"  {summary(play)}")

    if len(plays) == len(PERSONAS):
        played = puzzle.model_copy(update={"plays": plays}).to_json_dict()
        require_valid(played)
        echo("\nOfficial checker: PASS")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(played, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            save_moves(out, moves)
            echo(f"Saved to {out}")
