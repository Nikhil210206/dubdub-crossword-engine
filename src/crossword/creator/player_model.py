"""What the creator believes about each persona: P(solve | persona, bucket). This is what it learns.

A bucket describes how reachable a word is for one persona. Each rate is a Beta-Binomial
mean: a fixed starting belief plus observed results. The persona's own results count in
full; the other personas' count at half weight, because the same model plays all three.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from crossword.config import BORROW_WEIGHT, PERSONAS, PRIOR_SOLVE_RATE, PRIOR_WEIGHT, Persona
from crossword.models import Level, PersonaName, Play, StrictModel, Topic

Bucket = Literal[
    "full/easy",
    "full/easy/part",
    "full/hard",
    "headline/easy/shown",
    "headline/easy/shown/part",
    "headline/easy/hidden",
    "headline/easy/hidden/part",
    "headline/hard/shown",
    "headline/hard/hidden",
]
BUCKETS: tuple[Bucket, ...] = get_args(Bucket)


def _name(reads_full: bool, level: str, in_headline: bool | None) -> str:
    return f"full/{level}" if reads_full else f"headline/{level}/{'shown' if in_headline else 'hidden'}"


# Answers that are part of a name start with the same rate as the rest, so an untrained creator
# treats them alike. Only plays can teach it that one is harder than the other.
START_RATE: dict[str, float] = {
    bucket: next(rate for key, rate in PRIOR_SOLVE_RATE.items() if _name(*key) == bucket.removesuffix("/part")) for bucket in BUCKETS
}


def bucket_for(persona: Persona, topic: Topic, level: Level, in_headline: bool, part_of_name: bool) -> Bucket:
    """Hard clues are not split by name: a puzzle has too few of them to learn from."""
    return _name(topic == persona.topic, level, in_headline) + ("/part" if part_of_name and level == "easy" else "")


class Observation(BaseModel):
    """One attempted word: which persona, how reachable it was, and whether it was solved."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    persona: PersonaName
    bucket: Bucket
    solved: bool


class Counts(StrictModel):
    solved: int = 0
    missed: int = 0


class PlayerModel(StrictModel):
    """Only raw counts are stored, so the saved file shows exactly what was learned and from what."""

    counts: dict[PersonaName, dict[Bucket, Counts]] = {}

    def beta(self, persona: str, bucket: str) -> tuple[float, float]:
        """The two Beta parameters: weighted solves and weighted misses, starting belief included."""
        solves, misses = START_RATE[bucket] * PRIOR_WEIGHT, (1 - START_RATE[bucket]) * PRIOR_WEIGHT
        for who, buckets in self.counts.items():
            if seen := buckets.get(bucket):
                weight = 1.0 if who == persona else BORROW_WEIGHT
                solves += weight * seen.solved
                misses += weight * seen.missed
        return solves, misses

    def rate(self, persona: str, bucket: str) -> float:
        solves, misses = self.beta(persona, bucket)
        return solves / (solves + misses)

    def updated(self, observations: Iterable[Observation]) -> PlayerModel:
        """A new model with these results added. The original is left alone (the baseline relies on that)."""
        new = self.model_copy(deep=True)
        for o in observations:
            seen = new.counts.setdefault(o.persona, {}).setdefault(o.bucket, Counts())
            if o.solved:
                seen.solved += 1
            else:
                seen.missed += 1
        return new


def observations_from(
    play: Play, words: Mapping[str, tuple[Topic, Level, bool, bool]], answers: Mapping[str, str]
) -> list[Observation]:
    """Turns one play into results. `words` maps word id to (topic, clue level, answer in headline, part of a name).

    Words never reached because the persona gave up are left out: we don't know what would
    have happened, and counting them as misses would make the creator too pessimistic.
    """
    persona = next(p for p in PERSONAS if p.name == play.persona)
    return [
        Observation(
            persona=play.persona, bucket=bucket_for(persona, *words[a.word]), solved=a.guess == answers[a.word]
        )
        for a in play.attempts
    ]


def brier_score(model: PlayerModel, observations: Sequence[Observation]) -> float:
    """Mean squared gap between the predicted chance and what happened. Lower is better; 0.25 is a coin flip."""
    if not observations:
        raise ValueError("no observations to score")
    return sum((model.rate(o.persona, o.bucket) - o.solved) ** 2 for o in observations) / len(observations)
