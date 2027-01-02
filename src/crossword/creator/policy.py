"""Everything the creator has learned after a given round. Written by code, one file per round."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from crossword.config import PERSONAS
from crossword.creator import candidates, clues
from crossword.creator.player_model import BUCKETS, Bucket, PlayerModel
from crossword.models import PersonaName, StrictModel
from crossword.news.commoncrawl import write_atomically

_LABELS = {"easy": "EASY clues", "hard": "HARD clues", "both": "All clues"}


class Lesson(StrictModel):
    """One instruction for the clue writer, in the model's own words."""

    id: str  # "R2.1" is the first lesson added after round 2
    applies_to: Literal["easy", "hard", "both"]
    text: str
    evidence: str
    changed_after_round: int

    def line(self) -> str:
        return f"{_LABELS[self.applies_to]}: {self.text}"


class Policy(StrictModel):
    round: int  # 0 is the untrained creator
    learned_from: str | None  # the news date of the round it learned from
    creator: str
    player_fingerprint: str
    prompt_hashes: dict[str, str]
    player_model: PlayerModel
    lessons: list[Lesson]

    def lesson_lines(self) -> list[str]:
        return [x.line() for x in self.lessons]


def _prompt_hashes() -> dict[str, str]:
    from crossword.creator import reflect  # it needs the lessons defined above

    prompts = {"answers": candidates.PROMPT, "clues": clues.PROMPT, "reflection": reflect.PROMPT}
    return {name: hashlib.sha256(text.encode()).hexdigest()[:16] for name, text in prompts.items()}


def untrained_policy(creator: str, player_fingerprint: str) -> Policy:
    return Policy(
        round=0,
        learned_from=None,
        creator=creator,
        player_fingerprint=player_fingerprint,
        prompt_hashes=_prompt_hashes(),
        player_model=PlayerModel(),
        lessons=[],
    )


def policy_path(folder: Path, round: int) -> Path:
    return folder / f"policy_round_{round}.json"


def save_policy(policy: Policy, folder: Path) -> Path:
    path = policy_path(folder, policy.round)
    write_atomically(path, (policy.model_dump_json(indent=1) + "\n").encode())
    return path


def load_policy(path: Path) -> Policy:
    return Policy.model_validate_json(path.read_text(encoding="utf-8"))


# --- What changed between two policies ---


class RateChange(StrictModel):
    persona: PersonaName
    bucket: Bucket
    before: float
    after: float


class LessonChange(StrictModel):
    id: str
    before: str
    after: str


class PolicyChange(StrictModel):
    rates: list[RateChange]
    added: list[Lesson]
    changed: list[LessonChange]
    removed: list[Lesson]

    @property
    def lessons_changed(self) -> bool:
        return bool(self.added or self.changed or self.removed)


def diff(old: Policy, new: Policy) -> PolicyChange:
    rates = [
        RateChange(persona=p.name, bucket=b, before=before, after=after)
        for b in BUCKETS
        for p in PERSONAS
        if abs((after := new.player_model.rate(p.name, b)) - (before := old.player_model.rate(p.name, b))) > 1e-9
    ]
    was, now = _by_id(old.lessons), _by_id(new.lessons)
    return PolicyChange(
        rates=rates,
        added=[x for i, x in now.items() if i not in was],
        changed=[
            LessonChange(id=i, before=was[i].line(), after=x.line()) for i, x in now.items() if i in was and was[i].line() != x.line()
        ],
        removed=[x for i, x in was.items() if i not in now],
    )


def _by_id(lessons: Sequence[Lesson]) -> dict[str, Lesson]:
    return {x.id: x for x in lessons}
