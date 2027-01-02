"""Sorts stories into the brief's topics and drops pages that make bad crossword material.

The topic decides who reads a story in full, so it comes from the section the outlet itself
filed the story under, never from words in the headline ("transport" contains "sport").
"""

from __future__ import annotations

import re

from crossword.models import Topic
from crossword.news.extract import Story, section_names

OUTLET_TOPICS: dict[str, Topic] = {
    **dict.fromkeys(("ESPNcricinfo", "Cricbuzz", "CricTracker", "Sportstar", "Goal", "Sky Sports", "Fox Sports Australia"), "sports"),
    **dict.fromkeys(
        ("Bollywood Hungama", "Pinkvilla", "Koimoi", "Filmfare", "Cinema Express", "Filmibeat", "OTTplay", "Variety")
        + ("Deadline", "The Hollywood Reporter", "Billboard", "Rolling Stone"),
        "entertainment",
    ),
}

SECTION_WORDS: dict[Topic, frozenset[str]] = {
    "sports": frozenset(
        "sport sports cricket football soccer ipl tennis hockey badminton kabaddi chess olympics athletics f1 "
        "motorsport motorsports boxing wrestling wwe golf nba nfl ufc mma basketball baseball".split()
    ),
    "entertainment": frozenset(
        "entertainment bollywood hollywood tollywood kollywood mollywood movie movies film films cinema music "
        "celebrity celebrities celebs tv television ott showbiz etimes".split()
    ),
    "current_affairs": frozenset(
        "politics political business economy economic markets market industry companies company corporate finance money banking "
        "budget tech technology gadgets ai startups startup government parliament election elections policy defence diplomacy".split()
    ),
}
# These only say where a story happened: /world/sports/ is sport, and plain /world/ is current affairs.
PLACE_WORDS = frozenset("nation national india bharat world international".split())

# Sections that are not news stories, or that give puzzles away.
SKIPPED_SECTIONS = frozenset(
    "astrology horoscope horoscopes photos photo gallery videos video webstories stories live liveblog podcast podcasts brand "
    "brandhub brandpost content partner partnered sponsored advertorial recipes lottery quiz puzzles games betting offers opinion "
    "editorial deals shopping".split()
)
SKIPPED_TITLES = re.compile(
    r"(?i)horoscope|rashifal|panchang|zodiac|numerolog|wordle|quordle|strands hints|connections (hints|answers)|crossword|sudoku|lottery|"
    r"\btickets?\b.*\b(price|prices|sale|buy|get)\b|how to (watch|get|buy)|where to watch|live (stream|score|update|telecast|blog)|\blive\b\s*[:|]|"
    r"(gold|silver|petrol|diesel).*\b(rate|price)s?\b.*today|(quote|thought|word) of the day|bank holiday|powerball|mega millions|\bweather\b.*\b(update|today|forecast|latest)\b|admit card|hall ticket|answer key|optical illusion|brain teaser|\brecipe|"
    r"dream11|fantasy (tips|team)|predicted (xi|line-?ups?)|betting|\bodds\b|(promo|bonus|redeem) codes?|stocks? to (buy|watch)|"
    r"(buy|sell) or (sell|hold)|year[- ]ender quiz|happy new year.*(wishes|messages|quotes)|(wishes|messages|quotes).*(whatsapp|share)"
)


def topic_of(story: Story) -> Topic | None:
    """The story's topic, or None if the page should not be used at all."""
    names = section_names(story)
    words = [set(re.findall(r"[a-z0-9]+", name)) for name in names]
    if SKIPPED_TITLES.search(story.title) or any(w & SKIPPED_SECTIONS for w in words):
        return None
    if story.outlet in OUTLET_TOPICS:
        return OUTLET_TOPICS[story.outlet]
    for section in words:  # the outermost section decides: /industry/media/entertainment/ is a business story
        for topic, known in SECTION_WORDS.items():
            if section & known:
                return topic
    return "current_affairs" if any(w & PLACE_WORDS for w in words) else "other"
