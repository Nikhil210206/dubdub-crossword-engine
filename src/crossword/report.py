"""The `report` command: did learning help? Reads saved files only, so it needs no key, model or news."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from crossword.config import FINAL_DATES, HELDOUT_DATES, PERSONAS, TARGET_BAND, TRAIN_DATES
from crossword.creator.player_model import BUCKETS, PlayerModel, brier_score
from crossword.creator.policy import Policy, load_policy
from crossword.evaluate import load_played
from crossword.improvement_log import BUCKET_NAMES, RoundRecord
from crossword.loop import Played, observations, persona_results

NOT_RUN = "Not run yet."


def build_report(log: Path, runs: Path, state: Path) -> str:
    records = _records(log / "improvement_log.jsonl")
    policy = _last_policy(state)
    trained = [(r.news_date, load_played(runs / "train" / f"round-{r.round}")) for r in records]
    frozen = _played(runs / "baseline" / "frozen")
    evaluated = {arm: _played(runs / "evaluate" / arm) for arm in ("learned", "frozen")}
    final_days = {d.isoformat() for d in FINAL_DATES}
    heldout = {arm: [x for x in plays if x[0] not in final_days] for arm, plays in evaluated.items()}
    finals = {arm: [x for x in plays if x[0] in final_days] for arm, plays in evaluated.items()}
    parts = [
        "# Results",
        "Written by `python -m crossword report` from the saved runs.",
        _sizes(),
        "## Training days",
        "The creator learned during these rounds, so it is only partly trained here. Round 1 is the same puzzle for both.",
        _versus({"learning": trained, "frozen": frozen}),
        "## Held-out days",
        "Training had finished, and neither creator had seen these days.",
        _versus(heldout),
        "## Final days",
        _versus(finals),
        "## Does it understand the readers better?",
        _same_words(heldout, finals, policy),
        "## What it believes now",
        _beliefs(policy),
        "## Lessons it wrote for itself",
        _lessons(policy),
    ]
    return "\n\n".join(parts) + "\n"


def _sizes() -> str:
    return (
        f"Every puzzle is played once by {len(PERSONAS)} readers. That is a small sample: {len(TRAIN_DATES)} training, "
        f"{len(HELDOUT_DATES)} held-out and {len(FINAL_DATES)} final days, and the plays of one puzzle are not independent."
    )


Days = Sequence[tuple[str, Played]]


def _versus(arms: dict[str, Days]) -> str:
    """Both creators side by side, only on days that both have played."""
    if not all(arms.values()):
        return NOT_RUN
    shared = set.intersection(*({day for day, _ in plays} for plays in arms.values()))
    if not shared:
        return NOT_RUN
    names = [p.name for p in PERSONAS]
    lines = [f"| Day | Creator | {' | '.join(names)} | In target |", "|---|---|" + "---|" * (len(names) + 1)]
    for day in sorted(shared):
        for arm, plays in arms.items():
            results = persona_results(dict(plays)[day])
            cells = [f"{'**' if r.in_target else ''}{r.solved}{'**' if r.in_target else ''}{' (gave up)' if r.gave_up else ''}" for r in results.values()]
            lines.append(f"| {day} | {arm} | {' | '.join(cells)} | {sum(r.in_target for r in results.values())} of {len(names)} |")
    lines.append("")
    for arm, plays in arms.items():
        results = [r for day, p in plays if day in shared for r in persona_results(p).values()]
        hits, away = sum(r.in_target for r in results), sum(_distance(r.solved) for r in results) / len(results)
        miss = sum(abs(r.expected - r.solved) for r in results) / len(results)
        lines.append(f"- **{arm}**: {hits} of {len(results)} plays in target, {away:.2f} words outside it on average, predictions off by {miss:.2f} words")
    return "\n".join(lines)


def _distance(solved: int) -> int:
    low, high = TARGET_BAND
    return max(low - solved, solved - high, 0)


def _same_words(heldout: dict[str, Days], finals: dict[str, Days], policy: Policy | None) -> str:
    puzzles = [p for group in (heldout, finals) for plays in group.values() for _, p in plays]
    if not puzzles or policy is None:
        return NOT_RUN
    untrained, seen = PlayerModel(), [observations(p) for p in puzzles]
    everything = [o for group in seen for o in group]
    before, after = brier_score(untrained, everything), brier_score(policy.player_model, everything)
    better = sum(brier_score(policy.player_model, s) < brier_score(untrained, s) for s in seen)
    return (
        f"Both sets of beliefs predict the same {len(everything)} tries at words from {len(puzzles)} puzzles made after training, by either creator. "
        "How easy the news was cannot explain a gap. The score is the Brier score: lower is better, and 0.25 is a coin flip.\n\n"
        f"Untrained beliefs: {before:.3f}, after training: {after:.3f}\n\n"
        f"The trained beliefs were closer on {better} of {len(puzzles)} puzzles."
    )


def _beliefs(policy: Policy | None) -> str:
    if policy is None:
        return NOT_RUN
    start, now = PlayerModel(), policy.player_model
    lines = [f"| Kind of word | {' | '.join(p.name for p in PERSONAS)} |", "|---|" + "---|" * len(PERSONAS)]
    for bucket in BUCKETS:
        cells = [f"{start.rate(p.name, bucket):.0%} → {now.rate(p.name, bucket):.0%}" for p in PERSONAS]
        lines.append(f"| {BUCKET_NAMES[bucket]} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _lessons(policy: Policy | None) -> str:
    if policy is None:
        return NOT_RUN
    return "\n".join(f"- {x.id}: {x.line()}" for x in policy.lessons) or "None in use."


# --- Reading saved files ---


def _records(path: Path) -> list[RoundRecord]:
    if not path.exists():
        return []
    return [RoundRecord.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _last_policy(state: Path) -> Policy | None:
    policies = [load_policy(p) for p in state.glob("policy_round_*.json")]
    trained = [p for p in policies if p.round > 0]
    return max(trained, key=lambda p: p.round, default=None)


def _played(folder: Path) -> list[tuple[str, Played]]:
    """Every finished puzzle in a folder of days. One that nobody has played yet is left out."""
    done = [load_played(p.parent) for p in sorted(folder.glob("*/puzzle.json"))]
    return [(p.puzzle.news_date, p) for p in done if any(play.attempts for play in p.puzzle.plays)]


def report_command(log: Path, runs: Path, state: Path, out: Path, echo: Callable[[str], None]) -> None:
    text = build_report(log, runs, state)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    echo(text)
    echo(f"Saved to {out}")
