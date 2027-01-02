"""The improvement log. Written by code after every round, always from the full list of records."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

from crossword.config import PERSONAS, TARGET_BAND, WORDS_PER_PUZZLE
from crossword.creator.player_model import BUCKETS, Counts
from crossword.creator.policy import PolicyChange
from crossword.creator.reflect import ReaderResult, WordResult
from crossword.models import PersonaName, StrictModel
from crossword.news.commoncrawl import write_atomically

BUCKET_NAMES = {
    "full/easy": "Read the story, easy clue",
    "full/easy/part": "Read the story, easy clue, answer is part of a name",
    "full/hard": "Read the story, hard clue",
    "headline/easy/shown": "Headline only, easy clue, answer in a headline",
    "headline/easy/shown/part": "Headline only, easy clue, answer in a headline and part of a name",
    "headline/easy/hidden": "Headline only, easy clue, answer not in a headline",
    "headline/easy/hidden/part": "Headline only, easy clue, answer not in a headline and part of a name",
    "headline/hard/shown": "Headline only, hard clue, answer in a headline",
    "headline/hard/hidden": "Headline only, hard clue, answer not in a headline",
}


class PersonaResult(StrictModel):
    expected: float  # words the creator expected to be solved, saved before the play
    chance_in_target: float
    solved: int
    in_target: bool
    gave_up: bool


class RoundRecord(StrictModel):
    round: int
    news_date: str
    puzzle_id: str
    personas: dict[PersonaName, PersonaResult]
    in_target: int  # of the three personas
    average_miss: float  # mean gap between words expected and words solved
    error: float  # Brier score of this round's predictions, word by word
    error_untrained: float  # the untrained creator's predictions for the same words
    words: list[WordResult]
    solved_by_kind: dict[str, Counts]
    rule_relaxed: bool
    swapped_out: dict[str, str]
    lessons_withdrawn: str  # why, if no puzzle could be made with them
    what_happened: str
    changes: PolicyChange
    refused_edits: list[str]
    creator: str
    player_fingerprint: str


def write_log(records: Sequence[RoundRecord], folder: Path) -> None:
    lines = "".join(r.model_dump_json() + "\n" for r in records)
    write_atomically(folder / "improvement_log.jsonl", lines.encode())
    write_atomically(folder / "improvement_log.md", as_markdown(records).encode())


def as_markdown(records: Sequence[RoundRecord]) -> str:
    low, high = TARGET_BAND
    names = [p.name for p in PERSONAS]
    first = records[0]
    lines = [
        "# Improvement log",
        "",
        "Written by `python -m crossword train` after every round. Nothing here is edited by hand.",
        "",
        f"- Goal: each reader solves {low} or {high} of the {WORDS_PER_PUZZLE} words.",
        f"- Creator: `{first.creator}`. It starts untrained and learns only from plays of puzzles it has already published.",
        f"- Player: frozen, fingerprint `{first.player_fingerprint[:12]}`. It is checked again before every round.",
        "",
        f"| Round | News | {' | '.join(names)} | In target | Average miss | Prediction error | Same words, untrained |",
        "|---|---|" + "---|" * (len(names) + 4),
    ]
    for r in records:
        cells = [_score(r.personas[n]) for n in names]
        lines.append(
            f"| {r.round} | {_day(r.news_date)} | {' | '.join(cells)} | {r.in_target} of {len(names)} "
            f"| {r.average_miss:.1f} words | {r.error:.3f} | {r.error_untrained:.3f} |"
        )
    lines += [
        "",
        '"5.4 → 7" means the creator expected 5.4 words and the reader solved 7. **Bold** is in target. Prediction error is the '
        "Brier score of the chance given to each word before the play: 0 is perfect and 0.25 is a coin flip. The last column "
        "scores the untrained creator's beliefs on the same words, so an easy or hard news day cannot explain a gap between the two.",
    ]
    for r in records:
        lines += ["", *_round(r, names)]
    return "\n".join(lines) + "\n"


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def _score(p: PersonaResult) -> str:
    solved = f"**{p.solved}**" if p.in_target else str(p.solved)
    return f"{p.expected:.1f} → {solved}{', gave up' if p.gave_up else ''}"


def _round(r: RoundRecord, names: Sequence[str]) -> list[str]:
    easy = sum(w.level == "easy" for w in r.words)
    lines = [
        f"## Round {r.round}: news of {_day(r.news_date)}",
        "",
        f"Puzzle `{r.puzzle_id}`: {easy} easy and {len(r.words) - easy} hard clues. Each cell shows the chance the creator gave, then what happened.",
        "",
        f"| Word | Clue | Level | {' | '.join(names)} |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for w in r.words:
        cells = [_cell(w.readers[n]) for n in names]
        lines.append(f"| {w.id} {w.answer} | {_plain(w.clue)} | {w.level} | {' | '.join(cells)} |")
    if r.swapped_out:
        lines += ["", "Words dropped because no clue passed the checks: " + "; ".join(f"{a} ({_plain(why)})" for a, why in r.swapped_out.items())]
    if r.rule_relaxed:
        lines += ["", "No grid had a word someone was likely to solve in every place, so that rule was dropped for this puzzle."]
    if r.lessons_withdrawn:
        lines += ["", f"The lessons were withdrawn, because no puzzle could be made with them: {_plain(r.lessons_withdrawn)}"]
    lines += ["", f"**What the creator concluded:** {_plain(r.what_happened) or 'nothing, because its reflection failed'}", "", "**What it changed**", ""]
    return lines + _lesson_lines(r) + _rate_table(r.changes, names)


def _cell(reader: ReaderResult) -> str:
    if reader.result == "not reached":
        return f"{reader.expected:.0%}, not reached"
    if reader.result == "solved":
        return f"{reader.expected:.0%}, solved"
    return f"{reader.expected:.0%}, missed ({reader.guess or 'no guess'})"


def _lesson_lines(r: RoundRecord) -> list[str]:
    c = r.changes
    lines = [f"- Added lesson {x.id}: {_plain(x.line())} (seen in: {_plain(x.evidence)})" for x in c.added]
    lines += [f'- Changed lesson {x.id} from "{_plain(x.before)}" to "{_plain(x.after)}"' for x in c.changed]
    lines += [f"- Removed lesson {x.id}: {_plain(x.line())}" for x in c.removed]
    lines += [f"- Refused by the code: {_plain(x)}" for x in r.refused_edits]
    return lines if c.lessons_changed else ["- No change to the lessons", *lines]


def _rate_table(change: PolicyChange, names: Sequence[str]) -> list[str]:
    if not change.rates:
        return ["- No change to its solve rates"]
    rates = {(x.bucket, x.persona): f"{x.before:.0%} → {x.after:.0%}" for x in change.rates}
    lines = ["- Its belief about each reader's chance of solving a word:", "", f"| Kind of word | {' | '.join(names)} |", "|---|" + "---|" * len(names)]
    for bucket in BUCKETS:
        cells = [rates.get((bucket, n), "same") for n in names]
        if set(cells) != {"same"}:
            lines.append(f"| {BUCKET_NAMES[bucket]} | {' | '.join(cells)} |")
    return lines


def _plain(text: str) -> str:
    """Keeps model-written text from breaking a table or adding its own formatting."""
    return " ".join(text.split()).replace("|", "/").replace("`", "'").replace("*", "")
