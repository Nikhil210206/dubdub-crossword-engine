"""Chooses the grid and the easy/hard clue mix with the best chance of 5 or 6 solves for every persona.

It relies only on the creator's own player model. It never asks the real player.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

from crossword.config import LAYOUTS_PER_PUZZLE, MAX_WORDS_PER_ARTICLE, MIN_BEST_RATE, PERSONAS
from crossword.creator.grid import Layout, build_layouts_parallel
from crossword.creator.player_model import PlayerModel, bucket_for
from crossword.creator.simulate import simulate
from crossword.models import Candidate, Level, StrictModel
from crossword.text import gives_away

LEVELS: tuple[Level, ...] = ("easy", "hard")
Rates = tuple[float, ...]  # one solve chance per persona, in PERSONAS order


class NoPuzzleError(RuntimeError):
    pass


class PersonaPrediction(StrictModel):
    """Saved before the puzzle is played, so predictions can be compared with results."""

    word_rates: dict[str, float]  # by answer
    distribution: list[float]
    expected_solved: float
    p_in_band: float
    p_gave_up: float


@dataclass(frozen=True)
class PuzzlePlan:
    layout: Layout
    levels: dict[str, Level]  # answer -> which clue to use
    score: float
    prediction: dict[str, PersonaPrediction]
    relaxed: bool  # True if no puzzle met MIN_BEST_RATE, so that rule was dropped


def enjoyment(layout: Layout, words: Sequence[Candidate]) -> float:
    """A small nudge, never big enough to outweigh a real difference in the solve odds."""
    crossings = sum(layout.crossings().values()) // 2
    repeats = len(words) - len({w.article_id for w in words})
    biggest_topic = max(Counter(w.topic for w in words).values())
    return 0.03 * min(crossings - 7, 3) - 0.05 * repeats - 0.05 * max(0, biggest_topic - 4)


def _fits_the_brief(words: Sequence[Candidate]) -> bool:
    """A word for every fan, and not too many from one story."""
    topics = {w.topic for w in words}
    most_from_one_article = max(Counter(w.article_id for w in words).values())
    return all(p.topic in topics for p in PERSONAS) and most_from_one_article <= MAX_WORDS_PER_ARTICLE


def _usable_levels(word: Candidate, puzzle: Sequence[Candidate]) -> list[Level]:
    """Both levels if no clues exist yet. Otherwise those that don't contain any answer in the puzzle."""
    if not word.clues:
        return list(LEVELS)
    return [
        level for level in LEVELS if level in word.clues and not any(gives_away(word.clues[level], w.answer) for w in puzzle)
    ]


def _best_mix(options: Sequence[Sequence[tuple[Level, Rates]]]) -> tuple[float, tuple[Level, ...]] | None:
    """Tries every easy/hard combination and returns the highest total chance of landing in the band."""
    best = None
    for mix in product(*options):
        total = sum(
            simulate([rates[i] for _, rates in mix], persona.miss_limit).p_in_band
            for i, persona in enumerate(PERSONAS)
        )
        if best is None or total > best[0] + 1e-12:  # ties keep the first, so results are repeatable
            best = total, tuple(level for level, _ in mix)
    return best


def _search(
    layouts: Sequence[Layout], by_answer: dict[str, Candidate], rates: dict[tuple[str, Level], Rates], min_rate: float
) -> tuple[float, Layout, tuple[Level, ...]] | None:
    best = None
    for layout in layouts:
        words = [by_answer[a] for a in layout.answers]
        if not _fits_the_brief(words):
            continue
        options = [
            [(level, r) for level in _usable_levels(w, words) if max(r := rates[w.answer, level]) >= min_rate]
            for w in words
        ]
        if not all(options):
            continue
        in_band, levels = _best_mix(options)
        score = in_band + enjoyment(layout, words)
        if best is None or score > best[0] + 1e-12:
            best = score, layout, levels
    return best


def choose_puzzle(layouts: Sequence[Layout], candidates: Sequence[Candidate], model: PlayerModel) -> PuzzlePlan:
    by_answer = {c.answer: c for c in candidates}
    if missing := [p.topic for p in PERSONAS if p.topic not in {c.topic for c in candidates}]:
        raise NoPuzzleError(f"no candidate answers for: {', '.join(missing)}")
    rates = {
        (c.answer, level): tuple(model.rate(p.name, bucket_for(p, c.topic, level, c.in_headline, c.part_of_name)) for p in PERSONAS)
        for c in candidates
        for level in c.clues or LEVELS
    }
    found = _search(layouts, by_answer, rates, MIN_BEST_RATE)
    relaxed = found is None
    if relaxed:  # keep an unattended run going, but record that the rule was dropped
        found = _search(layouts, by_answer, rates, 0.0)
    if found is None:
        raise NoPuzzleError(f"none of {len(layouts)} layouts has a word for every fan and clues that keep answers secret")
    score, layout, chosen = found
    levels = dict(zip(layout.answers, chosen))
    prediction = {}
    for i, persona in enumerate(PERSONAS):
        word_rates = {a: rates[a, level][i] for a, level in levels.items()}
        outcome = simulate(word_rates.values(), persona.miss_limit)
        prediction[persona.name] = PersonaPrediction(
            word_rates=word_rates,
            distribution=list(outcome.distribution),
            expected_solved=outcome.expected_solved,
            p_in_band=outcome.p_in_band,
            p_gave_up=outcome.p_gave_up,
        )
    return PuzzlePlan(layout, levels, score, prediction, relaxed)


def optimise(candidates: Sequence[Candidate], model: PlayerModel, seed: int) -> PuzzlePlan:
    """Builds many legal layouts for the day's answers, then picks the best one for this model."""
    layouts = build_layouts_parallel([c.answer for c in candidates], seed, LAYOUTS_PER_PUZZLE)
    return choose_puzzle(layouts, candidates, model)
