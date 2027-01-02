from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from crossword.config import FINAL_DATES, HELDOUT_DATES, OUTPUT_DIR, PERSONAS, ROOT, RUNS_DIR, STATE_DIR, TRAIN_DATES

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
def fetch(
    dates: Annotated[str, typer.Option(help="2026-12-18..2026-12-21, or days separated by commas")],
    force: Annotated[bool, typer.Option(help="Build days again even if they are already saved")] = False,
) -> None:
    """Download each day's news from Common Crawl. Needs no key. Shows counts, never headlines."""
    from crossword.news.commoncrawl import NewsError
    from crossword.news.fetch import fetch_days, parse_dates

    try:
        days = parse_dates(dates)
    except NewsError as exc:
        typer.echo(f"Cannot fetch: {exc}", err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(0 if fetch_days(days, force, typer.echo) else 1)


@app.command()
def create(
    date: Annotated[str, typer.Option(help="A development day, 2026-12-18 to 2026-12-21")],
    seed: Annotated[int, typer.Option(help="Changes which grids are tried, nothing else")] = 0,
) -> None:
    """Make one puzzle with the untrained creator, to try things out on a development day."""
    from crossword.creator.command import CreateError, create_dev_puzzle
    from crossword.creator.optimise import NoPuzzleError
    from crossword.llm.client import LLMError

    try:
        create_dev_puzzle(date, seed, typer.echo)
    except (CreateError, NoPuzzleError, LLMError) as exc:
        typer.echo(f"Cannot create: {exc}", err=True)
        raise typer.Exit(1) from exc


def _run_days(verb: str, dates: str, default: Sequence[date], command: Callable[[Sequence[date]], None]) -> None:
    """Runs a command over some days, and turns every expected failure into one clear line."""
    from crossword.checker import PuzzleRejected
    from crossword.creator.optimise import NoPuzzleError
    from crossword.evaluate import EvaluateError
    from crossword.llm.client import LLMError
    from crossword.loop import TrainError
    from crossword.news.commoncrawl import NewsError
    from crossword.news.fetch import parse_dates

    try:
        command(parse_dates(dates) if dates else default)
    except (TrainError, EvaluateError, NewsError, NoPuzzleError, PuzzleRejected, LLMError, RuntimeError) as exc:
        typer.echo(f"Cannot {verb}: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def train(
    dates: Annotated[str, typer.Option(help="The 5 training days (the default), or development days for practice")] = "",
    again: Annotated[bool, typer.Option("--again", help="Replace a run that is already finished")] = False,
) -> None:
    """Run every training round in one go: make a puzzle, have it played, learn, repeat."""
    from crossword.loop import train_command

    _run_days("train", dates, TRAIN_DATES, lambda days: train_command(days, again, typer.echo))


@app.command()
def baseline(dates: Annotated[str, typer.Option(help="Training days. Default: all 5")] = "") -> None:
    """Play the training days again with a creator that never learns, for comparison."""
    from crossword.evaluate import baseline_command

    _run_days("run the baseline", dates, TRAIN_DATES, lambda days: baseline_command(days, typer.echo))


@app.command()
def evaluate(dates: Annotated[str, typer.Option(help="Held-out days (the default), or final days once `final` has run")] = "") -> None:
    """Compare the trained creator with the untrained one on days that were not used for training."""
    from crossword.evaluate import evaluate_command

    _run_days("evaluate", dates, HELDOUT_DATES, lambda days: evaluate_command(days, typer.echo))


@app.command()
def final(dates: Annotated[str, typer.Option(help="Final days. Default: all 3")] = "") -> None:
    """Make the puzzles to submit, with the trained creator, and have them played."""
    from crossword.evaluate import final_command

    _run_days("make the final puzzles", dates, FINAL_DATES, lambda days: final_command(days, typer.echo))


@app.command()
def report(practice: Annotated[bool, typer.Option("--practice", help="Use the practice runs on development days")] = False) -> None:
    """Show whether learning helped. Reads saved results only, so it needs no key and no news."""
    from crossword.report import report_command

    if practice:
        dev = RUNS_DIR / "dev"
        report_command(dev / "train", dev, dev / "train" / "state", dev / "report.md", typer.echo)
    else:
        report_command(ROOT, RUNS_DIR, STATE_DIR, OUTPUT_DIR / "report.md", typer.echo)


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
