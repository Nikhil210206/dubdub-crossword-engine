"""The player's prompts. FROZEN: any change here changes the fingerprint and fails a test."""

from __future__ import annotations

from collections.abc import Sequence

from crossword.config import MAX_ARTICLE_WORDS, Persona
from crossword.models import Article
from crossword.player.engine import PuzzleView

INTERESTS = {
    "sports_fan": "a sports fan. You follow cricket, football and other sports closely",
    "entertainment_fan": "an entertainment fan. You follow films, music and celebrities closely",
    "current_affairs_fan": "a current affairs fan. You follow politics, business and technology closely",
}

READING_TEMPLATE = """You are {interest}. This is all the news you read today.

ARTICLES YOU READ IN FULL
{full_articles}

HEADLINES YOU ONLY GLANCED AT (you did not read these articles)
{headlines}

You are now solving a small crossword about today's news. Use what you read above, plus the general knowledge an ordinary person has. If you only saw a headline, you know nothing more about that story."""

PUZZLE_TEMPLATE = """These clues are still open. Each line shows: number | length | known letters | clue

{clues}

For every clue, give your best guess and how sure you are, from 0 (no idea) to 100 (certain).
- Each answer is one word in capital letters.
- Count the letters: a guess must have exactly the length shown and fit the known letters.
- If you have no idea, leave the guess empty and give 0."""

RETRY_TEMPLATE = """

Your last guess cannot be right: {problem}. Give a different word that fits, or leave the guess empty."""


def _trim(body: str) -> str:
    return " ".join(body.split()[:MAX_ARTICLE_WORDS])


def reading_prompt(persona: Persona, articles: Sequence[Article]) -> str:
    """Full text for the persona's own topic; the headline and nothing else for the rest."""
    full = [a for a in articles if a.topic == persona.topic]
    glanced = [a for a in articles if a.topic != persona.topic]
    return READING_TEMPLATE.format(
        interest=INTERESTS[persona.name],
        full_articles="\n\n".join(f"{a.title}\n{_trim(a.body)}" for a in full) or "(none)",
        headlines="\n".join(f"- {a.title}" for a in glanced) or "(none)",
    )


def puzzle_prompt(view: PuzzleView, problem: str | None = None) -> str:
    clues = "\n".join(f"{c.id} | {c.length} letters | {' '.join(c.pattern)} | {c.clue}" for c in view.clues)
    text = PUZZLE_TEMPLATE.format(clues=clues)
    return text + RETRY_TEMPLATE.format(problem=problem) if problem else text
