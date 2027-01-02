# Crossword engine: one page

*(Fill this in with real numbers after the final run. Keep it to one page.)*

## What I built
A creator agent that turns a day's news into a 9×9, 8-word crossword and learns a model of how each persona plays. A frozen 3-persona player agent (different model provider) plays every puzzle.

## Key choices
- **News:** Common Crawl's public news archive. It needs no key and has full text from outlets like The Times of India and Hindustan Times, so anyone can rebuild the same articles while the files stay online. A story's topic is the section its outlet filed it under. Cleaning rules were tuned on separate development days. The exception: an early feasibility sample that included 22, 24 and 27 Dec and 1 Jan prompted a few generic junk filters (puzzle hints, ticket guides, recipes).
- **Player:**
  - `qwen3:8b` running locally, frozen by weights digest and prompt hash, temperature 0
  - full text in-domain, headlines elsewhere
  - guesses every open clue, then plays the surest guess that fits
  - instant right/wrong feedback, and crossing letters fill in
  - stops at its miss limit
- **Creator's player model:** Beta-Binomial solve-rates in 9 shared buckets (reads full article or not × easy/hard clue × answer in headline, with easy clues split by whether the answer is one part of a longer name), where a persona's own results count in full and the other two count half. It's stable with only 24 observations per round, and it tracks uncertainty. Words never attempted because of a give-up are censored.
- **A blind spot found by rehearsing:** in practice runs the creator went to 8 easy clues and still expected only 3.5 to 4.9 solves, with nothing left to adjust. From a headline alone, readers solved 76% of easy clues for whole answers but 38% when the answer was part of a name (34 words, development days). It could not see that, so I gave it the split, with equal starting rates so the gap has to be learned. On made-up players with that gap, nine groups landed in target 56% of the time against 53% for six. With no gap they were level. It is also enough to matter: on three development days, a creator that knew the practice rates would give each reader about a 61% chance of landing in target, against 36% for the untrained one. I also tested word familiarity and echoing the headline: neither predicted anything, so neither went in.
- **Creator model:** `gpt-oss-120b` on Groq's free tier, which keeps no inputs by default. Its daily limit shaped the design: the model only names a word and its story, code does the checking, and clues are written for the 8 chosen words instead of all 30 or so answers.
- **Clue quality:** reading the first puzzles beside their articles showed four faults: giving away half a name ("Virat" for KOHLI), invented places, clues written like headlines, and a manager given the wrong club. Code now refuses the first two. For the others, the model fills in two boxes (a plain definition and a news detail) that code joins, and words mentioned only in passing are dropped. Asking for this in words alone did not work: clues kept coming back as headlines, and readers solved only 5 of 17 easy ones on 20 Dec. With two boxes they solved 15 of 18 on the same day (5 of the 8 words changed too).
- **Optimising for the target directly:** searches grid layouts × easy/hard clue variants to maximise each persona's exact P(5–6 solved). Every puzzle must have a word for each fan and no word nobody can solve, because "6 easy + 2 impossible" scores just as well but is dull to play.
- **3-level self-improvement:** calibrate the model → re-plan the mix → reflect and edit clue lessons. All automatic and versioned per round.
- **Lessons can't fight the maths:** reflection is told that code decides how many clues are easy or hard. Lessons may only make each level do its own job: easy clues solved by everybody, hard clues only by readers of the story. At most 2 edits a round, so each change can be traced to its cause. Code refuses lessons that name something from the puzzle, or that are about a clue level the round did not have (a practice run wrote a rule for hard clues after a round with none).
- **Proof built into training:** every round scores the current beliefs and the starting beliefs on the same new words, so an easy news day can't pass for learning.

## What I rejected and why
- Asking for the full list of lessons each round: a forgotten line would silently delete a lesson. It sends edits instead.
- Low thinking effort for reflection: its first lesson had the logic backwards (it wanted *more* detail in hard clues that were too easy). Saying what each kind of surprise means, plus medium effort, fixed that for about 450 more tokens a round.
- Letting the model think longer about clues: it nearly doubled the cost and did not fix the one false clue.
- Writing easy and hard clues for every possible answer: more than twice the tokens, for clues that are mostly thrown away.
- Cerebras for the creator: the same model with higher limits, but it needs a card on file.
- Testing candidate puzzles on the real player before publishing: it leaks the grader, so the "learning" would be trial and error.
- Fine-tuning a model: too little data in 5 rounds.
- The Guardian API: its terms ban using content with AI and keeping it over 24 hours.
- NewsAPI.ai: good data, but sign-up needs a work or college email. World News API: its terms ban storing articles.
- NewsAPI.org and scraping: truncated or fragile text.
- Separate solve-rates for every persona and bucket: too sparse with 120 results in total.
- Adding word familiarity to the player model: an obvious idea, but common words were solved less often than rare ones in practice (44% against 65%).
- A pure "LLM, make it easier" loop with no model: you can't check whether it learned anything.

## What the creator learned
- Set expectations honestly: on synthetic players, learning helped a lot when the players differed from the starting beliefs and slightly hurt when those beliefs were already right. (Tested in `tests/test_learning.py`, averaged over 5 trials each; replace with real results.)
- Biggest shifts in the player model: …
- Final lessons list: …

## Did it improve?

| Round | Date | Sports | Ent. | Curr. aff. | Band hits | Predicted-vs-actual error |
|---|---|---|---|---|---|---|
| 1 | | | | | /3 | |
| … | | | | | | |

Same held-out words, starting model vs round-5 model (Brier score): …

Learned vs frozen on held-out and final days (3 fixed seeds): …

Caveat: 5 rounds is a small sample.

## Where my player is unlike a real person
- It has perfect recall of everything it read, while people skim and forget.
- It gets instant right/wrong feedback, and each word gets one attempt with no revisits.
- It never gets tired, bored or distracted, and it plays the same way every time.
- Its general knowledge is an LLM's, and its personas are pure topic buckets.
- Next step: replace the simulated player with real play logs, which is dubdub's actual content-engine problem.
