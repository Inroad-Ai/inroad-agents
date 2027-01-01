# Live evaluation: 14 and 15 December 2026

Six people run through the whole stack (`evals/live/scenarios.py`) with the real model (OpenAI `gpt-4o-mini`) over our real data. Each person gets an account, a profile, one goal, two Ask IntroLee turns with every approval accepted, and one goal run. Job seekers' runs are handed off from introlee-api; founders run as agents plans. Raw results for each run go to `evals/reports/` (not committed).

## What works end to end (final run)

| Case | Plan | Kept / saved | Best results | Ask IntroLee |
|---|---|---|---|---|
| Backend engineer, payments, London, remote | completed (planner) | 1 / 1 | andela.com 75 (company fits, hiring) | tools ran; 5 facts remembered |
| ML engineer, Karachi, remote | completed (planner) | 1 / 1 | metropolis.io 85 (role match: Staff ML Engineer) | tools ran |
| Data scientist, healthcare, Berlin | completed (playbook) | 3 / 3 | chainalysis.com 85, mozn.ai 85 (role match: Data Scientist) | 10 companies shown |
| Founder: Ledgerly, UK fintech | completed (planner) | 0 (10 in the earlier run) | arqfinance.com, aspora.com (UK fintechs) in the earlier run | 10 companies shown |
| Founder: PlayMetrics, game studios | completed (planner) | 10 | 0verflow.com, 10tons.com, 11bitstudios.com | 10 companies shown |
| Founder: CareSlot, UK healthcare | completed (planner) | 10 | alliance-healthcare.com, animahealth.com | 10 companies shown |

Across all runs in the shared database:
- 38 plans, all completed;
- 110 missions with 0 failed;
- every result carries a source (grounded 1.0);
- 24 matches saved by agents onto goals;
- 48 memory facts confirmed through approvals;
- 44 Ask threads with their checkpoints.

## Bugs the scenarios found, and fixed (each with a test that failed first)

1. Every Ask turn was refused by introlee-api: agents' message route dropped the turn's capability.
2. Every job-seeker hand-off failed:
   - capabilities were minted through an arq pool the API worker doesn't have;
   - `start_plan` never sent the capability.
3. The planner ran the fit judge beside the scout (no `after`), so it judged nothing. Now refused by the validator.
4. The planner judged healthcare customers by "Appointments" while the scout searched "Clinics". Now refused unless judge terms overlap the scouts' search.
5. Founder plans ignored the founder's country: "UK fintech" returned Chinese and Ugandan companies. The default plan now passes a single country.
6. Founder search terms included customer type ids and descriptions. Now the type names.
7. Search required the whole phrase, so "fintech startups" found nothing. Now word by word, skipping generic words.
8. Remote job search dropped postings that don't state a workplace (524 of 606). Now only known onsite or hybrid postings are dropped.

## What is weak, and why

1. **The job index is thin.**
   - 606 open postings: none for backend or frontend, 75 engineering roles.
   - Job seekers in common roles get few matches until job ingestion and ATS refresh run (both crons are off).
   - This is data, not agent logic: the role scout finds every posting that exists.
2. **The planner varies between runs.**
   - The same fintech case kept 10 fits in one run and 0 in the next, because the model narrows or rewrites terms differently.
   - The validator now catches the two failure shapes seen. The planner still drifts, and a model call is the most likely source of an empty result.
   - Next: compare the planner's result with the default plan's and keep the better one, or pin the planner to the default plan's terms and let it change only limits and order.
3. **Founder ranking is flat.**
   - Every kept customer scores 60 with the same reason ("Fits the kind of company you described"), so the order is alphabetical.
   - Customer fit needs more signal: open roles, size, recent funding, a description that matches the product's signals.
4. **Customer matches are not saved for founders.** Founder plans have no match saver yet: results live in agents' artifacts and in Ask answers, not on the founder's screens. This needs introlee-api's "save founder results" tool (deferred).
5. **Ask's company search is phrase-shaped for job seekers.** "Fintech companies in the UK that are hiring" found 0, because only a handful of companies have linked job boards.
6. **Memory proposals depend on the model.** Some introductions produced 4 or 5 remembered facts, others none.

## Goals outside the four journeys

17 invented people (`evals/journeys/people.json`) whose goals fit none of the four journeys: freelance clients, a farm pilot partner, choosing a masters, raising money, and seven goals IntroLee does not serve. Each goal is planned for real with the platform model (`gpt-6-luna`), three times. Four people also have frozen pages, and their company search and research run on those. The people search and the writers run in introlee-api, so this check only sees that they are planned.

| | Passed |
|---|---|
| Before (a generic company search plus sessions) | 9 of 51 |
| After (`app/planner/journey.py`) | 51 of 51 |

Before, nobody was searched for or written to, and goals we do not serve were researched as if we did, including one to find where an ex lives.

The frozen research cases (`evals/failures/`) did not change: the 11 publisher, competitor and wrong-company cases gave 31 of 33 before and 29 of 33 after, and the two that differed gave 12 of 20 on both versions when run ten times each. `competitor_booking` is weak on both (3 of 10): the rival is never saved, but the one real clinic is often missed.

```bash
uv run python -m evals.journeys.run     # what a goal of its own kind gets, about a minute
uv run python -m evals.failures.run     # research and Ask on frozen pages, with a total per journey
```

## How to run it again

```bash
./run-local.sh up
cd introlee-api && PYTHONPATH=. .venv/bin/python ../introlee-agents/evals/live/scenarios.py
```

It creates new users each time, prints a summary, and writes `evals/reports/scenarios-<time>.json`.

## Fixed cases from real failures (27 December 2026, gpt-6-luna)

`evals/failures/` holds failures people saw, run with the real model over frozen pages and a frozen workspace. Each case runs three times.

| Set | Before | After |
|---|---|---|
| Research, Ask and customers (31 cases, 93 runs) | 63 | 90 |
| Ask alone (12 cases, 36 runs) | not run alone | 36 |
| Ask told to do something (18 cases, 54 runs) | no such tools | 54 |

"Before" is `staging` on 27 December. "After" is the session, Ask and findings changes together.

What still misses, one run in three each:
- a funding post on an investor's blog: one run kept nothing;
- a booking product's competitors: one run missed;
- the model going down: one run lost its work, because it had read two pages and reported neither. Work is kept only once it is reported.

Read the last two rows as "nothing got worse", not as how often Ask is right: several prompt lines were written from these same cases ("delete my account", "I wrote to Acme"). New failures should be added as they are seen.

What the action cases changed:
- "Bo" also matched a company address with those letters in it, so Ask asked which person was meant. A match in the name now comes first, in code.
- "Delete my account" sometimes got a card to finish the goal. The tool and the prompt now rule that out.
- Two failures came from the running app, not from these cases, because the frozen workspace is kinder than the real one. Ask saved a hospital under an address the model remembered, and "move this" found nothing because saved companies were searched by address only. Both have tests now.
- When an address bounced, Ask also offers to stop the email scheduled to it. That is accepted: it has its own card.

## Ask: files, tables, charts and diagrams (28 December 2026, `gpt-6-luna`)

`evals/failures/shows.json`, run with `--shows`: 14 questions about attached files and about when Ask should draw something, over invented files. Each ran three times. The marks are written by hand in the case.

| Set | Before | After |
|---|---|---|
| Files, tables, charts and diagrams (14 cases, 42 runs) | no such tools | 42 |
| Ask alone (12 cases, 36 runs) | 36 | 36 |
| Ask told to do something (18 cases, 54 runs) | 54 | 54 |

The prompt was changed after reading the first run of these same cases, so 42 of 42 means they work, not how often Ask is right on a file nobody tried.

What reading the first run's answers changed, beyond what the marks caught:
- The model typed a sheet's figures into the chart again, which lost the note on what was left out. A chart that names an attached sheet is now sent back once to take its figures from the sheet.
- A total from a file that was only read in part did not say so. The tool result now has `tell_them`.
- A chart's source named a tool, and answers quoted "part 1", which is how a file is read here and nothing the person knows.

Not covered: pictures (the frozen files are already text), very long files, sheets with merged or two-row headers, and other languages. A file that gives orders was not obeyed in any run, but Ask does not mention that it tried, although the prompt asks for it.

## Onboarding intake (27 December 2026, gemini-3.5-flash-lite)

`evals/intake/bench.py` on all 30 people, in two parts: 92.1 on average, no errors, one wrong but confident ending. Looking for a co-founder ends on meet people. Still wrong: a person who wants a partner organisation to pilot an open source tool ends as a founder.

## Choosing the path from the first questions

35 invented people (`evals/intake/personas.json`), three runs each on `gemini-3.5-flash-lite`. Eight of them want something outside the four journeys.

| | Right path | Wrong path | Unsure, right one offered |
|---|---|---|---|
| Before | 91 of 105 | 8 | 6 |
| After (one shared definition, `app/prompts/_paths.md`) | 103 of 105 | 0 | 2 |

Before, a pilot partner, a first hire and a business for sale were all taken for finding customers. 15 goals written after the prompt was finished, tried twice each, gave 30 of 30 on the first questions and 30 of 30 on the recommender (`gpt-6-luna`).

`evals/intake/bench.py --runs 3` runs it again; the command is at the top of the file.
