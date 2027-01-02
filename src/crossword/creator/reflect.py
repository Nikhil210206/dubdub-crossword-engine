"""After a round, the model reads how the puzzle was played and edits its list of clue-writing lessons.

It only sees what a published puzzle shows: the clues, the creator's own predictions and the
readers' guesses. Code checks every edit, so a bad one is refused instead of breaking the next round.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from crossword.config import MAX_EDITS_PER_ROUND, MAX_LESSON_WORDS, MAX_LESSONS, PERSONAS, REFLECTION_EFFORT
from crossword.creator.player_model import Counts, Observation
from crossword.creator.policy import Lesson, Policy
from crossword.llm.client import InvalidOutputError, LLMClient, Message
from crossword.models import Level, PersonaName, StrictModel, Topic
from crossword.text import fold_accents, gives_away

MIN_LESSON_WORDS = 4

PROMPT = """You coach the clue writer of a daily news crossword. Three readers play the same 8-word puzzle, and the goal is that each of them solves 5 or 6 of the 8 words.

How it works
- Every reader sees all of the day's headlines. Each reader also reads the full stories on one topic: {{topics}}.
- Readers see each clue, the number of letters and any crossing letters. They get one try per word. A guess that does not fit is sent back once.
- Code decides how many clues are EASY and how many are HARD, and learns the solve rates by itself. So never ask for easier or harder clues in general.
- Your lessons go straight to the clue writer. They should make each level do its own job:
  EASY: solved by everybody, even a reader who saw only the headline.
  HARD: solved by a reader who read the story, and by few others.
- A clue is a short definition of the answer, a comma, then a fact from the story, in at most 14 words. The writer may not use the answer, the rest of a name, letter counts or facts from outside the story. Lessons cannot change these rules.

Round {{round}}, the biggest surprises first
{{words}}

Words solved and missed in each round
{{history}}

Lessons in use now
{{lessons}}

Work out why the surprises happened, then edit the lessons.
- An EASY clue that was missed did not make its answer plain. The wrong guesses show what it made the reader think of.
- A HARD clue solved by a reader who saw only headlines could be answered from general knowledge or a headline, so it gave too much away.
- A HARD clue missed by the reader who read the story was too vague, or used a detail nobody would remember.

Reply with
- "what_happened": one or two plain sentences on why readers did better or worse than expected.
- "edits": at most {{max_edits}}, and an empty list if the clues did their job or the results look like chance. Lessons you leave out of the edits stay as they are. Up to {{max_lessons}} lessons can be in use.
  - "action": "add", "change" or "remove". Remove or change a lesson if the results since it was added show it does not help.
  - "lesson": the id of the lesson to change or remove. Leave it empty for a new one.
  - "applies_to": "easy", "hard" or "both".
  - "text": one instruction to the clue writer, of at most {{max_words}} words, that would help with any day's news. Be concrete: say what to put in the definition or in the news fact. Never mention a person, team, film or answer from this puzzle.
  - "evidence": the answers in this round that show it is needed."""


class ReaderResult(StrictModel):
    expected: float  # the creator's predicted chance, saved before the play
    result: Literal["solved", "missed", "not reached"]
    guess: str = ""
    rejected: list[str] = []  # guesses that did not fit the grid


class WordResult(StrictModel):
    """How one word went for all three readers."""

    id: str
    answer: str
    topic: Topic
    level: Level
    in_headline: bool
    part_of_name: bool
    clue: str
    headline: str
    readers: dict[PersonaName, ReaderResult]

    @property
    def surprise(self) -> float:
        """How far the results were from the predictions. Words nobody reached say nothing."""
        return sum(abs(r.expected - (r.result == "solved")) for r in self.readers.values() if r.result != "not reached")


class Edit(BaseModel):
    action: Literal["add", "change", "remove"]
    lesson: str
    applies_to: Literal["easy", "hard", "both"]
    text: str
    evidence: str


class Reflection(BaseModel):
    what_happened: str
    edits: list[Edit]


@dataclass(frozen=True)
class Lessons:
    """The list for the next round, and why any edit was refused."""

    lessons: list[Lesson]
    what_happened: str
    refused: list[str]


SolveTable = Mapping[str, Counts]


def solve_table(observations: Sequence[Observation]) -> dict[str, Counts]:
    """Solved and missed by clue level and by whether the reader had read the story."""
    table: dict[str, Counts] = {}
    for o in observations:
        reading, level = o.bucket.split("/")[:2]
        row = table.setdefault(f"{level}, {'read the story' if reading == 'full' else 'headline only'}", Counts())
        if o.solved:
            row.solved += 1
        else:
            row.missed += 1
    return dict(sorted(table.items()))


# --- Asking ---


def _describe(word: WordResult) -> str:
    shown = "in a headline" if word.in_headline else "not in any headline"
    kind = "part of a longer name" if word.part_of_name else "a whole answer"
    lines = [f"{word.answer} ({kind}) - {word.level.upper()} - {word.topic} - {shown}", f"  Clue: {word.clue}", f"  Headline: {word.headline}"]
    for persona in PERSONAS:
        r = word.readers[persona.name]
        read = "read the story" if persona.topic == word.topic else "saw only headlines"
        if r.result == "not reached":
            lines.append(f"  {persona.name} ({read}): not reached")
            continue
        how = "solved" if r.result == "solved" else f"MISSED with {r.guess}" if r.guess else "MISSED, no guess"
        misfit = f"; {', '.join(r.rejected)} did not fit" if any(r.rejected) else ""
        lines.append(f"  {persona.name} ({read}): expected {r.expected:.0%}, {how}{misfit}")
    return "\n".join(lines)


def reflection_messages(policy: Policy, round: int, words: Sequence[WordResult], history: Sequence[SolveTable]) -> list[Message]:
    lessons = [f"{x.id} ({x.applies_to}, since round {x.changed_after_round + 1}): {x.text}" for x in policy.lessons]
    rounds = [
        f"Round {n}: " + "; ".join(f"{name} {c.solved} of {c.solved + c.missed} solved" for name, c in table.items())
        for n, table in enumerate(history, start=round - len(history) + 1)
    ]
    fill = {
        "topics": ", ".join(f"{p.name} reads {p.topic}" for p in PERSONAS),
        "round": str(round),
        "words": "\n".join(_describe(w) for w in sorted(words, key=lambda w: (-w.surprise, w.id))),
        "history": "\n".join(rounds),
        "lessons": "\n".join(lessons) or "None yet",
        "max_edits": str(MAX_EDITS_PER_ROUND),
        "max_lessons": str(MAX_LESSONS),
        "max_words": str(MAX_LESSON_WORDS),
    }
    prompt = PROMPT
    for name, text in fill.items():
        prompt = prompt.replace("{{" + name + "}}", text)
    return [{"role": "user", "content": prompt}]


# --- Checking and applying the edits ---


def _tidy(text: str) -> str:
    text = re.sub(r"(?i)^(for )?(easy|hard|all|both)( clues?)?\s*[:,]\s*", "", " ".join(text.split()).strip("\"'“” "))
    return (text[:1].upper() + text[1:]).rstrip(" .")


def lesson_problem(text: str, words: Sequence[WordResult], others: Sequence[Lesson]) -> str | None:
    """Why a lesson cannot be used, or None if it is fine."""
    size = len(text.split())
    if size < MIN_LESSON_WORDS:
        return "too short to act on"
    if size > MAX_LESSON_WORDS:
        return f"longer than {MAX_LESSON_WORDS} words"
    if re.search(r"(?i)\bletters?\b|\bspell|\banagram|\brhym|\bsyllable", text):
        return "the clue checks refuse hints about letters"
    if named := _names_from(text, words):
        return f"{named} names something from this puzzle, so it would not help on another day"
    if any(text.lower() == x.text.lower() for x in others):
        return "it is already a lesson"
    return None


def _names_from(text: str, words: Sequence[WordResult]) -> str | None:
    """An answer, or a capitalised word taken from this round's clues and headlines."""
    if found := next((w.answer for w in words if gives_away(text, w.answer)), None):
        return found
    seen = {n.lower() for w in words for n in re.findall(r"\b[A-Z][A-Za-z]+", fold_accents(f"{w.clue} {w.headline}"))}
    later_words = text.split(" ", 1)[-1]  # the first word always has a capital
    return next((n for n in re.findall(r"\b[A-Z][a-z]+", fold_accents(later_words)) if n.lower() in seen), None)


def _apply(edits: Sequence[Edit], policy: Policy, round: int, words: Sequence[WordResult]) -> tuple[list[Lesson], list[str]]:
    lessons, refused, added = list(policy.lessons), [], 0
    played = {"both", *(w.level for w in words)}
    for edit in edits[:MAX_EDITS_PER_ROUND]:
        text, wanted = _tidy(edit.text), edit.lesson.strip()
        place = next((i for i, x in enumerate(lessons) if x.id == wanted), None)
        if edit.action != "add" and place is None:
            refused.append(f"{edit.action}: there is no lesson {wanted or '(blank)'}")
            continue
        if edit.action == "remove":
            del lessons[place]
            continue
        others = [x for i, x in enumerate(lessons) if i != place or edit.action == "add"]
        problem = lesson_problem(text, words, others)
        if edit.applies_to not in played:
            problem = f"there were no {edit.applies_to} clues this round to learn it from"
        if edit.action == "add" and len(lessons) >= MAX_LESSONS:
            problem = f"there are already {MAX_LESSONS} lessons"
        if problem:
            refused.append(f'{edit.action} "{text}": {problem}')
            continue
        if edit.action == "add":
            added += 1
            wanted = f"R{round}.{added}"
        new = Lesson(id=wanted, applies_to=edit.applies_to, text=text, evidence=edit.evidence, changed_after_round=round)
        if edit.action == "add":
            lessons.append(new)
        else:
            lessons[place] = new
    if len(edits) > MAX_EDITS_PER_ROUND:
        refused.append(f"{len(edits) - MAX_EDITS_PER_ROUND} more, because at most {MAX_EDITS_PER_ROUND} edits are allowed a round")
    return lessons, refused


def reflect(policy: Policy, round: int, words: Sequence[WordResult], history: Sequence[SolveTable], client: LLMClient) -> Lessons:
    """`history` holds one solve table per round so far, ending with this one."""
    try:
        thinker = client.variant(reasoning_effort=REFLECTION_EFFORT)
        reply = thinker.ask(reflection_messages(policy, round, words, history), Reflection)
    except InvalidOutputError as exc:  # not worth stopping an unattended run for
        return Lessons(list(policy.lessons), "", [f"the whole reflection: {exc}"])
    lessons, refused = _apply(reply.edits, policy, round, words)
    return Lessons(lessons, " ".join(reply.what_happened.split()), refused)
