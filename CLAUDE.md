# CLAUDE.md: dubdub Crossword Engine

You are helping Nikhil build an assignment for dubdub's AI Engineer (Intern, Content Engine) role.
**Deadline: Sunday 3 January 2027, 11:59 pm IST.** Aim to finish by Sunday evening.

Read these first, in this order:
1. `docs/brief.pdf`: the official assignment (source of truth)
2. `docs/PLAN.md`: the agreed design and timeline (follow it; propose changes before making them)
3. `starter/check_puzzle.py` and `starter/sample_puzzle.json`: the exact output format and validator

## What we are building

- **Creator agent (learns):** turns one day's news into a 9×9 crossword with exactly 8 connected words. Every clue and answer comes from that day's news.
- **Player agent (frozen):** plays every puzzle as 3 personas (`sports_fan`, `entertainment_fan`, `current_affairs_fan`).
  - Each persona reads full articles on its own topics and headlines only for the rest.
  - The miss limits are 3, 4 and 6 misses in a row.
  - The player has no memory, never changes and never sees answers.
- **Self-improvement loop:** 5 rounds on 5 different days, run by ONE command. After each round the creator reads the plays, updates itself and makes the next puzzle. No human edits between rounds.
- **Target:** every persona solves 5 or 6 of 8 words.
- **Final run:** the trained creator on 3 unseen days (31 Dec 2026, 1 Jan 2027, 2 Jan 2027). The outputs are `final-1.json`, `final-2.json` and `final-3.json`.

## Non-negotiable rules

1. **Never edit `starter/check_puzzle.py` or `starter/sample_puzzle.json`.** Import `check()` from the starter file and use it as a hard gate before any puzzle is saved or played.
2. **The player is frozen.**
   - Its model, prompt and settings live in config and are never modified by training code.
   - Temperature 0.
   - Keep a test that fails if the player's prompt or config hash changes.
3. **The player never sees answers.**
   - Build player prompts only from a sanitized view: clue, length and known crossing letters.
   - Keep a test that asserts no unsolved answer appears in the puzzle part of any player prompt. (The articles naturally contain answers; that is "having read the news".)
4. **The creator must not pre-test puzzles on the real player.** It predicts with its own learned player model and learns only from plays of puzzles it has already published.
5. **No hand edits between rounds.** `train` runs all 5 rounds in one process. Everything the creator learns is written by code to `state/policy_round_{k}.json`.
6. **The improvement log is written by code** (`improvement_log.md` + `improvement_log.jsonl`). Each round records:
   - news date
   - predicted vs actual solved per persona
   - `gave_up` flags
   - band hits
   - what the creator changed (policy diff + lessons added, edited or removed)
7. **Grounding:** every answer must appear (letters-only, case-insensitive, on whole-word boundaries) in its source article's title or body from that day. `source.published_date` must equal `news_date`.
8. **IDs, row, col and direction are computed from the grid**, never written by an LLM.
9. **Keep the date splits separate:**
   - dev: 18–21 Dec 2026
   - train: 22, 23, 24, 26, 27 Dec 2026
   - held-out evaluation (learned vs frozen, after training): 28, 29, 30 Dec 2026
   - final: 31 Dec 2026, 1 Jan 2027, 2 Jan 2027

   All days are IST calendar days. Never tune anything while looking at the final days.
10. **Reproducibility:**
    - LLM calls at temperature 0, cached on disk keyed by a hash of model + messages + params.
    - News is cached per day in `data/news/`. Never commit article text, prompts or `.cache/`.
    - Log model IDs and prompt hashes.

## Checker traps (handle these in code)

- **Every run of 2+ letters in the grid is a word.** Words may touch only where they truly cross. No side-by-side letters, and no letter directly before a word's first cell or after its last cell.
- **"Clue contains the answer" is tested on letters only, lowercased.** `ACE` fails against a clue containing "space race". Prefer answers of 4+ letters; lint every clue with the exact checker rule. Also reject clues containing the answer's stem.
- Answers must be unique, A–Z only, at least 3 letters.
- Exactly 8 words, all connected.
- Topic must be one of `sports | entertainment | current_affairs | other`.
- **Plays are checked move by move:**
  - no attempts after the miss limit is reached
  - `gave_up` = (final streak ≥ limit)
  - `words_solved` = distinct correct words
  - an empty guess = a miss

## Git and authorship (Nikhil's standing rule)

- **Never run `git commit` or `git push`, and never create commits, tags or PRs.** Nikhil commits and pushes himself.
- Never add "Co-Authored-By", "Generated with Claude" or similar lines anywhere.
- You may run `git status` and `git diff`, and suggest a commit message in chat.

## Secrets

- API keys go in `.env` (gitignored). Keep `.env.example` updated with variable names only.
- Never print keys, hard-code them or write them into logs or cached files.

## Stack and conventions

- Python 3.11+. Use `pyproject.toml` with a `src/crossword` package. Run with `python -m crossword <command>` (typer CLI).
- Use pydantic v2 models for Article, Candidate, Word, Puzzle, Attempt and Play. The Puzzle JSON shape must equal the starter format exactly.
- Dependencies: httpx, pydantic, typer, python-dotenv, wordfreq, numpy, pytest, plus the official LLM SDKs (`openai`, used for Cerebras and Groq). Ask before adding anything else.
- News: Common Crawl's news archive (CC-NEWS), read with httpx. No key or account. Not NewsAPI.ai (needs a college or work email), not the Guardian (its terms ban AI use and keeping content over 24 hours), not World News API (its terms ban storing articles).
- The outlet list, topic rules and page filters in `src/crossword/news/` are tuned on the dev days only (a few generic junk filters came from an earlier feasibility sample that included 22, 24, 27 Dec and 1 Jan). Never print or read headlines from the final days while building.
- LLM access goes through one small client (`src/crossword/llm/client.py`) with JSON output, retries and the disk cache. Models are set in `config.py` and can be swapped via `.env`.
- Use a different model provider for the player than for the creator: `gpt-oss-120b` on Groq's free tier creates (8K tokens a minute, 200K tokens and 100 calls a day, so keep prompts small), `qwen3:8b` plays locally in Ollama. Only send article text to providers that don't train on it.
- Use type hints and small functions. Write comments only where the logic is not obvious.
- Use a seeded RNG (`random.Random(seed)`) for grid search and simulation. Never use the global random module.

## Commands (target)

```bash
python -m crossword doctor   # checks keys, models and starter files
python -m crossword fetch --dates 2026-12-18..2027-01-02
python -m crossword train --dates 2026-12-22,2026-12-23,2026-12-24,2026-12-26,2026-12-27
python -m crossword baseline --dates <train days>
python -m crossword evaluate --dates 2026-12-28,2026-12-29,2026-12-30   # learned vs frozen, after training
python -m crossword final --dates 2026-12-31,2027-01-01,2027-01-02
python -m crossword play --puzzle outputs/final/final-3.json --persona sports_fan --verbose
python -m crossword report
python starter/check_puzzle.py outputs/final/*.json
pytest -q
```

## Milestones (build in this order; stop and show results after each)

- **M0** Setup: pyproject, venv, `.env.example`, LLM client, one test call per service, player speed test.
- **M1** News: fetch, cache, corpus builder, category → topic mapping, `fetch` command.
  - Exit check: 3 dates each give full bodies, 12+ usable articles per topic and a real publication time.
- **M2** Grid builder + numbering + checker gate. Do this early, because it is the hardest part.
  - Exit check: 200 random builds from a word list all PASS the checker.
- **M3** Player: knowledge packs, game engine (instant check, crossings fill in, miss streak, give-up), personas, plays JSON.
  - Exit check: plays `starter/sample_puzzle.json` and the output passes the checker.
- **M4** Creator v0: LLM candidates (answer, topic, article, evidence, in_headline, `easy` and `hard` clue variants), grounding check, clue lint, assemble.
  - Exit check: one dev-day round passes end to end, then the player check: guesses are mostly legal, every persona solves most easy clues, and fans beat headline-only readers on hard clues.
- **M5** Player model (Beta-Binomial over 9 shared buckets, 6 until 2 Jan, with a small per-persona adjustment; give-up-censored words excluded) + exact simulator + optimiser that maximises Σ P(5 ≤ solved ≤ 6), with at least 1 word per persona's domain and no word nobody is expected to solve.
- **M6** Reflection (lessons list, max 6, focused on the biggest prediction surprises) + policy versioning + `train` loop + improvement log writer.
- **M7** `baseline` (frozen round-1 creator, learning off) + `evaluate` (held-out days, fixed seeds) + `report` (band hits, predicted-vs-actual error, learned vs frozen) + README.

## How to work

- Start each milestone by stating a short plan. Then write the tests, then the code, then run the tests.
- After every puzzle-producing change, run the checker on the output. Never claim something passes without running it.
- Keep functions pure where possible. The game engine and grid builder must have no LLM calls.
- If something in the brief or checker is ambiguous, say what you assumed in the README's "Assumptions" section instead of guessing silently.
- Keep `docs/ONE_PAGER_TEMPLATE.md` notes updated as decisions are made. Record what was chosen, what was rejected and why.
