# The Ask Introlee judge

A second model reads finished Ask Introlee turns and says whether each was good, and why.
Both finished and failed turns are read: "done" only means the turn did not crash.

## Run it

```bash
uv run python -m evals.judge.run --dry-run                       # shows what would be sent
uv run python -m evals.judge.run --provider openai --model gpt-6-luna
```

`--limit`, `--days` and `--thread` choose the turns; `--no-save` skips the admin console.
Set `JUDGE_PROVIDER`, `JUDGE_MODEL` and `JUDGE_API_KEY` in `.env` to leave the flags out.

| Provider | Models | Needs |
|---|---|---|
| `openai` | GPT | a key |
| `gemini` | Gemini | a key |
| `qwen` | Qwen on ModelScope, or any OpenAI-style host with `JUDGE_BASE_URL` | a key |
| `anthropic` | Claude, such as `claude-opus-5` | a key |

Use a different model from the agent's: a model tends to be kind to its own work.

## From the admin console

Agent observability, Evals, "Run an evaluation": choose one to four models and a key for
each, and they all score the same turns. `app/observability/judging.py` runs it inside the
agents API. A key given there is used for that run only and is written nowhere; without one,
the key in `.env` is used. Progress is in Redis for 7 days, the scores in LangSmith.

## What it does

1. `cases.py` reads the turn from LangSmith: the agent's instructions, the conversation,
   each tool and its result, and the reply. The person's name, emails and phone numbers are
   removed. A person with no saved name is left out, because it could not be removed. Other
   people's names in a chat stay.
2. The judge answers six questions (`rubric.py`). The score and pass are worked out in code.
   A turn that did not answer, invented a fact or acted without approval never passes.
3. Scores are saved to LangSmith (project `<LANGSMITH_PROJECT>-evals`) as kind `ask_judge`, and
   on the turn itself. A turn that stopped with an
   error before any answer fails without asking the judge. A turn the judge could not score is
   counted apart, never as a failure.

It refuses to run in production.
