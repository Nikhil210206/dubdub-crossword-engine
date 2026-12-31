# dubdub Crossword Engine

Two agents: a **creator** that turns one day's news into a 9×9 crossword with 8 connected words and improves itself from how players play, and a frozen **player** that plays each puzzle as three personas (sports, entertainment, current affairs).

> Work in progress. See `docs/PLAN.md` for the design. Setup, commands, model IDs and assumptions are filled in at milestone M7.

## Quick start (to be finalised)

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
ollama pull qwen3:8b   # the frozen player runs locally
cp .env.example .env   # add your keys
python -m crossword doctor   # checks keys, models and starter files
python -m crossword fetch --dates 2026-12-18..2027-01-02
python -m crossword train --dates 2026-12-22,2026-12-23,2026-12-24,2026-12-26,2026-12-27
python -m crossword final --dates 2026-12-31,2027-01-01,2027-01-02
python starter/check_puzzle.py outputs/final/*.json

# Watch the player solve the official sample (made-up news, needs only Ollama)
python -m crossword play --puzzle starter/sample_puzzle.json --news tests/fixtures/sample_news.json --verbose
```

## Assumptions
- News days are IST calendar days, using each article's publication time.
- Each persona gets one attempt per word and never revisits a miss. The checker would allow more.
- A guess that cannot fit (wrong length or clashing letters) gets one retry, then counts as an empty guess. The rejected guesses are not part of the puzzle file.
- `gave_up` is true when the miss limit is reached, even if that happens on the last word. The official checker requires this.
- Articles on `other` topics are headline-only for all three personas.
- The creator's odds assume the player tries its likeliest words first and that words are solved independently.
- "No word that nobody is expected to solve" means at least one persona has a predicted chance of 50% or more.
- (Add more as they come up.)
