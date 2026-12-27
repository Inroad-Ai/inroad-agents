# Live evaluation: 14 and 15 December 2026

Six people run through the whole stack (`evals/live/scenarios.py`) with the real model (OpenAI `gpt-4o-mini`) over our real data. Each person gets an account, a profile, one goal, two Ask Inroad turns with every approval accepted, and one goal run. Job seekers' runs are handed off from inroad-api; founders run as agents plans. Raw results for each run go to `evals/reports/` (not committed).

## What works end to end (final run)

| Case | Plan | Kept / saved | Best results | Ask Inroad |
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

1. Every Ask turn was refused by inroad-api: agents' message route dropped the turn's capability.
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
4. **Customer matches are not saved for founders.** Founder plans have no match saver yet: results live in agents' artifacts and in Ask answers, not on the founder's screens. This needs inroad-api's "save founder results" tool (deferred).
5. **Ask's company search is phrase-shaped for job seekers.** "Fintech companies in the UK that are hiring" found 0, because only a handful of companies have linked job boards.
6. **Memory proposals depend on the model.** Some introductions produced 4 or 5 remembered facts, others none.

## How to run it again

```bash
./run-local.sh up
cd inroad-api && PYTHONPATH=. .venv/bin/python ../inroad-agents/evals/live/scenarios.py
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

## Onboarding intake (27 December 2026, gemini-3.5-flash-lite)

`evals/intake/bench.py` on all 30 people, in two parts: 92.1 on average, no errors, one wrong but confident ending. Looking for a co-founder ends on meet people. Still wrong: a person who wants a partner organisation to pilot an open source tool ends as a founder.
