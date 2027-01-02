"""Makes one finished puzzle: choose the grid, write the clues, swap words that fail, check it."""

from __future__ import annotations

from collections.abc import Sequence

from crossword.checker import require_valid, stub_plays
from crossword.config import MAX_SWAPS
from crossword.creator.clues import ClueWriter, Job
from crossword.creator.optimise import NoPuzzleError, PersonaPrediction, PuzzlePlan, optimise
from crossword.creator.player_model import PlayerModel
from crossword.llm.client import LLMClient
from crossword.models import Article, Candidate, Level, Play, Puzzle, Source, StrictModel, Word
from crossword.news.corpus import DayNews


class WordNote(StrictModel):
    answer: str
    level: Level
    in_headline: bool
    part_of_name: bool = False
    article_id: str


class Prediction(StrictModel):
    """What the creator expects. Saved before anyone plays, and kept out of the puzzle file."""

    puzzle_id: str
    seed: int
    words: dict[str, WordNote]  # by word id
    personas: dict[str, PersonaPrediction]
    relaxed: bool
    swapped_out: dict[str, str]  # answers dropped because no clue worked, and why


def make_puzzle(
    news: DayNews,
    candidates: Sequence[Candidate],
    model: PlayerModel,
    client: LLMClient,
    seed: int,
    puzzle_id: str,
    lessons: Sequence[str] = (),
) -> tuple[Puzzle, Prediction]:
    articles = {a.id: a for a in news.articles}
    writer = ClueWriter(client, lessons)
    pool = {c.answer: c for c in candidates}
    swapped: dict[str, str] = {}
    for _ in range(MAX_SWAPS + 1):
        try:
            plan = optimise(list(pool.values()), model, seed)
        except NoPuzzleError as exc:
            raise NoPuzzleError(f"{exc}. Dropped for lack of a working clue: {swapped or 'none'}") from exc
        jobs = [Job(pool[a], plan.levels[a], articles[pool[a].article_id]) for a in plan.layout.answers]
        clues, failed = writer.write(jobs)
        if not failed:
            puzzle = _assemble(plan, pool, clues, articles, news.news_date, puzzle_id)
            require_valid(puzzle.to_json_dict())
            return puzzle, _predict(plan, pool, puzzle, seed, swapped)
        swapped |= failed
        for answer in failed:
            del pool[answer]
    raise NoPuzzleError(f"no working clues after {MAX_SWAPS} swaps: {swapped}")


def _assemble(
    plan: PuzzlePlan, pool: dict[str, Candidate], clues: dict[str, str], articles: dict[str, Article], day: str, puzzle_id: str
) -> Puzzle:
    words = []
    for placed in plan.layout.numbered():
        word = pool[placed.answer]
        article = articles[word.article_id]
        words.append(
            Word(
                id=placed.id,
                direction=placed.direction,
                row=placed.row,
                col=placed.col,
                answer=placed.answer,
                clue=clues[placed.answer],
                topic=word.topic,
                source=Source(title=article.title, url=article.url, published_date=article.published_date),
            )
        )
    plays = [Play(**p) for p in stub_plays()]
    return Puzzle(puzzle_id=puzzle_id, news_date=day, grid=plan.layout.rows(), words=words, plays=plays)


def _predict(plan: PuzzlePlan, pool: dict[str, Candidate], puzzle: Puzzle, seed: int, swapped: dict[str, str]) -> Prediction:
    notes = {
        w.id: WordNote(
            answer=w.answer,
            level=plan.levels[w.answer],
            in_headline=pool[w.answer].in_headline,
            part_of_name=pool[w.answer].part_of_name,
            article_id=pool[w.answer].article_id,
        )
        for w in puzzle.words
    }
    return Prediction(
        puzzle_id=puzzle.puzzle_id, seed=seed, words=notes, personas=plan.prediction, relaxed=plan.relaxed, swapped_out=swapped
    )
