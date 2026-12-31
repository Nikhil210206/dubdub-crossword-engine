from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from crossword.config import PERSONAS

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """A news crossword creator that learns from how a frozen player plays."""


@app.command()
def doctor() -> None:
    """Check keys, models and starter files. Never prints a key."""
    from crossword.doctor import run_checks

    results = run_checks()
    for result in results:
        typer.echo(f"{'OK  ' if result.ok else 'FAIL'}  {result.name}: {result.detail}")
    raise typer.Exit(0 if all(r.ok for r in results) else 1)


@app.command()
def play(
    puzzle: Annotated[Path, typer.Option(help="Puzzle JSON file. It is never modified.")],
    persona: Annotated[str, typer.Option(help="sports_fan, entertainment_fan, current_affairs_fan or all")] = "all",
    news: Annotated[Path | None, typer.Option(help="News file. Default: data/news/<news_date>.json")] = None,
    out: Annotated[Path | None, typer.Option(help="Save the puzzle with the new plays (needs all personas)")] = None,
    verbose: Annotated[bool, typer.Option(help="Show every move and the grid filling in")] = False,
    live: Annotated[bool, typer.Option(help="Ignore saved replies and ask the model again")] = False,
) -> None:
    """Have the frozen player solve a puzzle."""
    from crossword.checker import PuzzleRejected
    from crossword.llm.client import LLMError
    from crossword.player.command import PlayInputError, play_file

    names = [p.name for p in PERSONAS] if persona == "all" else [persona]
    try:
        play_file(puzzle, names, news, out, verbose, live, typer.echo)
    except (PlayInputError, PuzzleRejected, LLMError, RuntimeError) as exc:
        typer.echo(f"Cannot play: {exc}", err=True)
        raise typer.Exit(1) from exc
