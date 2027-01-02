"""Writes the clues for a chosen grid, and refuses any clue that breaks a rule.

Clues are written after the grid is chosen, for its 8 words only. Writing easy and hard
clues for every possible answer would cost more than twice as many tokens.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from crossword.config import CLUE_WORDS_ASKED, MAX_CLUE_WORDS
from crossword.creator.candidates import mentions, same_family, sentences
from crossword.llm.client import LLMClient, Message
from crossword.models import Article, Candidate, Level
from crossword.text import fold_accents, gives_away

PASSAGE_WORDS = 110
# Capitalised only because they start a sentence, so they are not part of a name.
LINK_WORDS = frozenset("the a an and but for in on at of by to with from as after before when while if his her its their this that".split())

PROMPT = """You write clues for a daily news crossword in India. Each clue has two parts, which are joined with a comma:
- "definition": a plain noun phrase of 2 to 7 words saying what the answer itself is, as a dictionary or a Who's Who would
- "news": a phrase of 3 to 8 words that carries on from it with a fact from today's text

Examples
- UMBRELLA: "Rain shelter you carry" + "banned from the stands at Eden Gardens"
- MESSI: "Surname of Argentina's World Cup-winning captain" + "greeted by huge crowds in Kolkata"
- TITANIC: "James Cameron's film about a doomed ship" + "back in cinemas this week"

Write two different clues for each answer below, at the level shown.
- EASY: anybody who glanced at today's headlines gets it at once. The definition gives what the answer is best known for: the sport and team, the product, the star or director. An ordinary word gets its everyday meaning. The news part points to the headline.
- HARD: only somebody who read the story gets it. The definition says only what kind of thing it is, such as "Airline" or "Surname of a rugby league great". The news part uses a detail from the text that is not in the headline. One answer fits and nothing else does.

Rules
- Both parts together have at most {{max}} words.
- The definition must be true of the answer itself, not of somebody else in the story. Check who did what, and to whom.
- If the answer is one part of a name, say which part: "Surname of...", "First name of...", "Last word in the name of...". Never use the rest of that name: no VIRAT for KOHLI, no DELHI for CAPITALS.
- Never use the answer, part of it, or a word from the same family. Never use any of these either, because they are other answers in the puzzle: {{answers}}
- Never add a place, number, name or event that is not in the text, and keep numbers and time spans exact: 11 years is not "a decade".
- Do not mention "the story", "the article", letter counts or the news site.
{{lessons}}
{{words}}"""


class TwoParts(BaseModel):
    """Separate parts, because one free line kept coming back as a headline that never said what the answer is."""

    definition: str
    news: str

    def joined(self) -> str:
        return tidy(f"{self.definition.strip(' ,.;:')}, {self.news.strip(' ,.;:')}")


class ClueLine(BaseModel):
    answer: str
    first: TwoParts
    second: TwoParts


class ClueSheet(BaseModel):
    clues: list[ClueLine]


@dataclass(frozen=True)
class Job:
    """One clue to write."""

    word: Candidate
    level: Level
    article: Article


def passage(article: Article, answer: str) -> str:
    """The opening sentence and the sentences that mention the answer, in the order they were written."""
    lines = sentences(article.body)
    useful = sorted(range(len(lines)), key=lambda i: (not (i == 0 or mentions(lines[i], answer)), i))
    kept, words = [], 0
    for i in useful:
        kept.append(i)
        words += len(lines[i].split())
        if words >= PASSAGE_WORDS:
            break
    return " ".join(" ".join(lines[i] for i in sorted(kept)).split()[: 2 * PASSAGE_WORDS])


def clue_messages(jobs: Sequence[Job], answers: Iterable[str], lessons: Sequence[str], rejected: Mapping[str, str]) -> list[Message]:
    """With no lessons this is exactly the untrained creator's prompt."""
    blocks = []
    for job in jobs:
        block = f"{job.word.answer} - {job.level.upper()}\nHeadline: {job.article.title}\nText: {passage(job.article, job.word.answer)}"
        if job.word.answer in rejected:
            block += f"\nYour earlier clues were refused: {rejected[job.word.answer]}. Write new ones that avoid this."
        blocks.append(block)
    learned = "\nLessons from how earlier puzzles were played\n" + "\n".join(f"- {x}" for x in lessons) + "\n" if lessons else ""
    prompt = PROMPT.replace("{{max}}", str(CLUE_WORDS_ASKED)).replace("{{answers}}", ", ".join(sorted(answers)))
    return [{"role": "user", "content": prompt.replace("{{lessons}}", learned).replace("{{words}}", "\n\n".join(blocks))}]


def tidy(clue: str) -> str:
    """Drops a trailing full stop, a length hint such as (5), and quotes around the whole clue."""
    clue = clue.replace("\u2011", "-").replace("\u202f", " ")  # special hyphens and spaces this model likes
    clue = re.sub(r"\s*\(\d+(\s*letters?)?\)\s*$", "", " ".join(clue.split())).rstrip(" .,")
    if len(clue) > 1 and clue[0] in "\"“'‘" and clue[-1] in "\"”'’" and not re.search(r"[\"“”]", clue[1:-1]):
        clue = clue[1:-1].rstrip(". ")
    return clue[:1].upper() + clue[1:]


def problem_with(clue: str, answer: str, puzzle_answers: Iterable[str], article: Article) -> str | None:
    """Why this clue cannot be used, in words the model can act on. None if it is fine."""
    words = re.findall(r"[^\W\d_]+", fold_accents(clue))
    if len(clue.split()) < 3:
        return "too short to be fair"
    if len(clue.split()) > MAX_CLUE_WORDS:
        return f"longer than {MAX_CLUE_WORDS} words"
    if gives_away(clue, answer):
        return "it contains the answer"
    if family := next((w for w in words if same_family(w, answer)), None):
        return f'"{family}" is too close to the answer'
    if leaked := next((a for a in puzzle_answers if a != answer and gives_away(clue, a)), None):
        return f"it contains {leaked}, another answer in the puzzle"
    if re.search(r"(?i)\b(this|the) (article|story|report|headline|passage|text)\b|\b\d+[- ]letters?\b|\banagram\b", clue):
        return "it talks about the article or the letters instead of giving a clue"
    if partner := next((w for w in words if w.lower() in _name_partners(answer, article)), None):
        return f'"{partner}" is printed right next to the answer, so it gives the name away'
    if made_up := _numbers(clue) - _numbers(f"{article.title} {article.body}"):
        return f"{', '.join(sorted(made_up))} is not in the text"
    if unknown := _unknown_names(clue, article):
        return f"{', '.join(unknown)} is not in the text"
    return None


def _name_partners(answer: str, article: Article) -> set[str]:
    """Names next to the answer, in lower case: "virat" for KOHLI, "delhi" for CAPITALS.

    A word the article also prints without a capital, such as "studio", is ordinary and gives nothing away.
    """
    text = fold_accents(f"{article.title}. {article.body}")
    before = re.findall(rf"\b([A-Z][a-z]+) (?i:{answer})\b", text)
    after = re.findall(rf"\b(?i:{answer}) ([A-Z][a-z]+)", text)
    ordinary = LINK_WORDS | set(re.findall(r"\b[a-z]+\b", text))
    return {w.lower() for w in before + after} - ordinary


def _unknown_names(clue: str, article: Article) -> list[str]:
    """Names in the clue that the article never mentions. The first word is skipped: it always has a capital."""
    known = set(re.findall(r"[a-z]+", fold_accents(f"{article.title} {article.body}").lower()))
    names = re.findall(r"[A-Z][A-Za-z]+", fold_accents(clue.split(" ", 1)[-1]))
    return [n for n in names if n.lower() not in known and not any(same_family(n, w) for w in known)]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,.]*", text)}


class ClueWriter:
    """Remembers usable clues, so swapping one word never pays for the other seven again."""

    def __init__(self, client: LLMClient, lessons: Sequence[str] = ()):
        self.client = client
        self.lessons = tuple(lessons)
        self._written: dict[tuple[str, Level], list[str]] = {}

    def write(self, jobs: Sequence[Job]) -> tuple[dict[str, str], dict[str, str]]:
        """One good clue for each answer, and the reason for every answer that has none after two tries."""
        answers = [job.word.answer for job in jobs]
        rejected: dict[str, str] = {}
        for _ in range(2):
            chosen, missing = {}, []
            for job in jobs:
                clue, why = self._best(job, answers)
                if clue:
                    chosen[job.word.answer] = clue
                else:
                    missing.append(job)
                    if why:
                        rejected[job.word.answer] = why
            if not missing:
                return chosen, {}
            self._ask(missing, answers, rejected)
        results = {job.word.answer: self._best(job, answers) for job in jobs}
        return {a: clue for a, (clue, _) in results.items() if clue}, {a: why or "no clue" for a, (clue, why) in results.items() if not clue}

    def _best(self, job: Job, answers: Sequence[str]) -> tuple[str | None, str | None]:
        """The first saved clue with nothing wrong, or what was wrong with the last one."""
        why = None
        for clue in self._written.get((job.word.answer, job.level), []):
            why = problem_with(clue, job.word.answer, answers, job.article)
            if why is None:
                return clue, None
        return None, why

    def _ask(self, jobs: Sequence[Job], answers: Sequence[str], rejected: Mapping[str, str]) -> None:
        sheet = self.client.ask(clue_messages(jobs, answers, self.lessons, rejected), ClueSheet)
        replies = {fold_accents(line.answer).strip().upper(): line for line in sheet.clues}
        for job in jobs:
            if line := replies.get(job.word.answer):
                self._written.setdefault((job.word.answer, job.level), []).extend([line.first.joined(), line.second.joined()])
