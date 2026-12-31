"""Plays a puzzle as one persona. Holds no state between games, so nothing can be remembered."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from pydantic import BaseModel, create_model

from crossword.config import PERSONAS, PLAYER_SPEC, Persona
from crossword.llm.client import InvalidOutputError, LLMClient
from crossword.models import Article, Play, Puzzle, StrictModel, Word
from crossword.player.engine import ClueView, Game, PuzzleView, guess_problem
from crossword.player.identity import verify_player_model
from crossword.player.prompts import puzzle_prompt, reading_prompt
from crossword.text import fold_accents


class Move(StrictModel):
    """A record of one attempt, for the logs and the live demo. Holds no article text."""

    word: str
    pattern: str
    clue: str
    guess: str
    correct: bool
    confidence: int
    rejected: list[str]  # guesses that could not fit, before the final one
    miss_streak: int
    prompt_hash: str  # empty when no new question was needed
    seconds: float


OnMove = Callable[[Move, Game], None]


def player_client(use_cache: bool = True) -> LLMClient:
    return LLMClient(PLAYER_SPEC, use_cache=use_cache, preflight=verify_player_model)


class Guess(BaseModel):
    guess: str
    confidence: int  # 0 to 100


def move_schema(word_ids: Sequence[str]) -> type[BaseModel]:
    """The reply format: exactly one guess for each open clue."""
    return create_model("Move", **{word_id: (Guess, ...) for word_id in word_ids})


def _clean(guess: str) -> str:
    return re.sub(r"[^A-Z]", "", fold_accents(guess).upper())


PASS = Guess(guess="", confidence=0)


def choose_clue(view: PuzzleView, guesses: dict[str, Guess]) -> ClueView:
    """The surest guess that fits; if none fits, the surest that doesn't; ties go to the first listed clue."""

    def rank(clue: ClueView) -> tuple[bool, bool, int]:
        guess = guesses[clue.id]
        return bool(guess.guess) and guess_problem(clue.pattern, guess.guess) is None, bool(guess.guess), guess.confidence

    return max(view.clues, key=rank)


class PersonaPlayer:
    def __init__(self, persona: Persona, client: LLMClient):
        self.persona = persona
        self.client = client

    def play(
        self, words: Sequence[Word], articles: Sequence[Article], on_move: OnMove | None = None
    ) -> tuple[Play, list[Move]]:
        game = Game(words, self.persona.miss_limit)
        reading = reading_prompt(self.persona, articles)
        moves: list[Move] = []
        notes: dict[str, tuple[str, Guess]] = {}  # this game only: clue id -> (known letters, guess)
        while not game.finished:
            move = self._move(game, reading, notes)
            moves.append(move)
            if on_move:
                on_move(move, game)
        return game.play(self.persona.name), moves

    def _move(self, game: Game, reading: str, notes: dict[str, tuple[str, Guess]]) -> Move:
        view = game.view()
        seconds, prompt_hash = 0.0, ""
        # Only think again about clues whose known letters changed since the last guess.
        changed = [c for c in view.clues if notes.get(c.id, (None,))[0] != c.pattern]
        if changed:
            fresh = self._ask(reading, PuzzleView(clues=changed))
            notes.update({c.id: (c.pattern, fresh[c.id]) for c in changed})
            seconds, prompt_hash = self._cost()
        guesses = {c.id: notes[c.id][1] for c in view.clues}
        clue = choose_clue(view, guesses)
        choice, rejected = guesses[clue.id], []
        if problem := guess_problem(clue.pattern, choice.guess):
            rejected.append(choice.guess)
            choice = self._ask(reading, PuzzleView(clues=[clue]), problem)[clue.id]
            seconds += self._cost()[0]
            if guess_problem(clue.pattern, choice.guess):
                rejected.append(choice.guess)
                choice = PASS
        correct = game.attempt(clue.id, choice.guess)
        return Move(
            word=clue.id,
            pattern=clue.pattern,
            clue=clue.clue,
            guess=choice.guess,
            correct=correct,
            confidence=choice.confidence,
            rejected=rejected,
            miss_streak=game.miss_streak,
            prompt_hash=prompt_hash,
            seconds=round(seconds, 2),
        )

    def _ask(self, reading: str, view: PuzzleView, problem: str | None = None) -> dict[str, Guess]:
        messages = [
            {"role": "system", "content": reading},
            {"role": "user", "content": puzzle_prompt(view, problem)},
        ]
        ids = [c.id for c in view.clues]
        try:
            reply = self.client.ask(messages, move_schema(ids))
        except InvalidOutputError:
            return dict.fromkeys(ids, PASS)  # unusable output counts as a pass
        return {i: Guess(guess=_clean(getattr(reply, i).guess), confidence=getattr(reply, i).confidence) for i in ids}

    def _cost(self) -> tuple[float, str]:
        usage = self.client.last_usage
        return (usage.seconds, usage.prompt_hash) if usage else (0.0, "")


def play_all(
    puzzle: Puzzle, articles: Sequence[Article], client: LLMClient, on_move: OnMove | None = None
) -> tuple[Puzzle, dict[str, list[Move]]]:
    """All three personas play the same puzzle, each starting from scratch."""
    plays, moves = [], {}
    for persona in PERSONAS:
        play, moves[persona.name] = PersonaPlayer(persona, client).play(puzzle.words, articles, on_move)
        plays.append(play)
    return puzzle.model_copy(update={"plays": plays}), moves
