"""Exact odds of each score for one persona, given its chance of solving each word. No sampling, no LLM.

Assumes the player tries its most likely words first, and that words are solved independently.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from crossword.config import TARGET_BAND


@dataclass(frozen=True)
class Outcome:
    distribution: tuple[float, ...]  # distribution[k] = chance of solving exactly k words
    p_gave_up: float

    @property
    def p_in_band(self) -> float:
        low, high = TARGET_BAND
        return sum(self.distribution[low : high + 1])

    @property
    def expected_solved(self) -> float:
        return sum(k * p for k, p in enumerate(self.distribution))


def simulate(solve_rates: Iterable[float], miss_limit: int) -> Outcome:
    rates = tuple(sorted(solve_rates, reverse=True))
    if any(not 0 <= r <= 1 for r in rates):
        raise ValueError(f"solve rates must be between 0 and 1: {rates}")
    return _simulate(rates, miss_limit)


@lru_cache(maxsize=200_000)  # few distinct rate combinations exist, so nearly every lookup is a hit
def _simulate(rates: tuple[float, ...], miss_limit: int) -> Outcome:
    playing = {(0, 0): 1.0}  # (solved so far, misses in a row) -> probability
    final = [0.0] * (len(rates) + 1)
    p_gave_up = 0.0
    for rate in rates:
        after: dict[tuple[int, int], float] = defaultdict(float)
        for (solved, streak), chance in playing.items():
            after[solved + 1, 0] += chance * rate
            if streak + 1 == miss_limit:
                final[solved] += chance * (1 - rate)
                p_gave_up += chance * (1 - rate)
            else:
                after[solved, streak + 1] += chance * (1 - rate)
        playing = after
    for (solved, _), chance in playing.items():
        final[solved] += chance
    return Outcome(tuple(final), p_gave_up)
