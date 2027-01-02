"""The news sites we read: recognised outlets, mainly Indian and in English.

The archive also holds aggregators, press-release mills and machine-written sites. A fixed
list keeps those out.
"""

from __future__ import annotations

from urllib.parse import urlsplit

OUTLETS: dict[str, str] = {
    # General news, India
    "hindustantimes.com": "Hindustan Times",
    "timesofindia.indiatimes.com": "The Times of India",
    "indianexpress.com": "The Indian Express",
    "thehindu.com": "The Hindu",
    "ndtv.com": "NDTV",
    "news18.com": "News18",
    "indiatoday.in": "India Today",
    "india.com": "India.com",
    "deccanherald.com": "Deccan Herald",
    "telegraphindia.com": "The Telegraph India",
    "tribuneindia.com": "The Tribune",
    "freepressjournal.in": "Free Press Journal",
    "mid-day.com": "Mid-Day",
    "dnaindia.com": "DNA",
    "zeenews.india.com": "Zee News",
    "firstpost.com": "Firstpost",
    "theprint.in": "ThePrint",
    "scroll.in": "Scroll.in",
    "outlookindia.com": "Outlook India",
    "wionews.com": "WION",
    "etvbharat.com": "ETV Bharat",
    "ianslive.in": "IANS",
    "newsable.asianetnews.com": "Asianet Newsable",
    "thedailyjagran.com": "The Daily Jagran",
    "siasat.com": "The Siasat Daily",
    "newindianexpress.com": "The New Indian Express",
    "thestatesman.com": "The Statesman",
    "thehansindia.com": "The Hans India",
    "telanganatoday.com": "Telangana Today",
    "sakshipost.com": "Sakshi Post",
    "thenewsminute.com": "The News Minute",
    "onmanorama.com": "Onmanorama",
    "english.mathrubhumi.com": "Mathrubhumi English",
    "indiatvnews.com": "India TV",
    "timesnownews.com": "Times Now",
    "rediff.com": "Rediff",
    "aljazeera.com": "Al Jazeera",
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    # Business and technology
    "livemint.com": "Mint",
    "economictimes.indiatimes.com": "The Economic Times",
    "business-standard.com": "Business Standard",
    "moneycontrol.com": "Moneycontrol",
    "thehindubusinessline.com": "BusinessLine",
    "financialexpress.com": "Financial Express",
    "ndtvprofit.com": "NDTV Profit",
    "cnbctv18.com": "CNBC-TV18",
    # Entertainment
    "bollywoodhungama.com": "Bollywood Hungama",
    "pinkvilla.com": "Pinkvilla",
    "koimoi.com": "Koimoi",
    "filmfare.com": "Filmfare",
    "cinemaexpress.com": "Cinema Express",
    "filmibeat.com": "Filmibeat",
    "ottplay.com": "OTTplay",
    "variety.com": "Variety",
    "hollywoodreporter.com": "The Hollywood Reporter",
    "billboard.com": "Billboard",
    "rollingstone.com": "Rolling Stone",
    "deadline.com": "Deadline",
    # Sport
    "espncricinfo.com": "ESPNcricinfo",
    "cricbuzz.com": "Cricbuzz",
    "crictracker.com": "CricTracker",
    "sportstar.thehindu.com": "Sportstar",
    "goal.com": "Goal",
    "skysports.com": "Sky Sports",
    "foxsports.com.au": "Fox Sports Australia",
}


def outlet_for(url: str) -> str | None:
    """The outlet's name, or None for a site that is not on the list. The longest match wins."""
    labels = (urlsplit(url).hostname or "").lower().split(".")
    for start in range(len(labels) - 1):
        name = OUTLETS.get(".".join(labels[start:]))
        if name:
            return name
    return None
