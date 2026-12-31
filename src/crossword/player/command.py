"""The `play` command: load a puzzle and its news, play it, show it, check it, optionally save it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from crossword.checker import require_valid, stub_plays
from crossword.config import PERSONAS, TARGET_BAND, WORDS_PER_PUZZLE
from crossword.models import Play, Puzzle
from crossword.news.corpus import day_path, load_day
from crossword.player.engine import Game
from crossword.player.fingerprint import require_frozen_player
from crossword.player.persona import Move, PersonaPlayer, player_client

Echo = Callable[[str], None]


class PlayInputError(ValueError):
    pass


def _load(puzzle_path: Path, news_path: Path | None):
    if not puzzle_path.exists():
        raise PlayInputError(f"no puzzle at {puzzle_path}")
    raw = json.loads(puzzle_path.read_text(encoding="utf-8"))
    require_valid({**raw, "plays": stub_plays()})  # the gate: nothing invalid is ever played
    puzzle = Puzzle.model_validate(raw)
    path = news_path or day_path(puzzle.news_date)
    if not path.exists():
        raise PlayInputError(f"no news at {path}. Run `fetch` for {puzzle.news_date} first, or pass --news")
    try:
        day = load_day(path)
    except ValidationError as exc:
        raise PlayInputError(f"{path} is not a valid news file: {exc.errors()[0]['msg']}") from exc
    if day.news_date != puzzle.news_date:
        raise PlayInputError(f"the puzzle is from {puzzle.news_date} but the news is from {day.news_date}")
    return puzzle, day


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


def play_file(
    puzzle_path: Path, names: list[str], news: Path | None, out: Path | None, verbose: bool, live: bool, echo: Echo
) -> None:
    personas = [p for p in PERSONAS if p.name in names]
    if len(personas) != len(names):
        raise PlayInputError(f"unknown persona {names}; choose from {[p.name for p in PERSONAS]} or all")
    if out and len(personas) < len(PERSONAS):
        raise PlayInputError("--out needs all three personas, because the file format does")
    if out and out.resolve() == puzzle_path.resolve():
        raise PlayInputError("--out must not be the puzzle file itself")
    require_frozen_player()
    puzzle, day = _load(puzzle_path, news)
    client = player_client(use_cache=not live)

    plays = []
    for persona in personas:
        echo(f"\n{persona.name} (stops after {persona.miss_limit} misses in a row)")
        show = lambda move, game: echo(describe_move(len(game.attempts), move, game)) if verbose else None
        play, _ = PersonaPlayer(persona, client).play(puzzle.words, day.articles, show)
        plays.append(play)
        echo(f"  {summary(play)}")

    if len(plays) == len(PERSONAS):
        played = puzzle.model_copy(update={"plays": plays}).to_json_dict()
        require_valid(played)
        echo("\nOfficial checker: PASS")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(played, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            echo(f"Saved to {out}")
