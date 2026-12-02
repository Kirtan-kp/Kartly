# finetune/

Fine-tuning a small tool-calling model for Kartly's easy tier. Read [PLAN.md](PLAN.md) first:
it has the goal, the success criteria (fixed before training) and the rules that keep the
numbers honest. The decision record is ADR-063 in `DECISIONS.md`.

This folder is at **phase 1: evals and baselines**.

## What is here

| File | What it does |
|---|---|
| `evalgen.py` | Writes the dev and test eval splits to `evals/generated/` (79 cases each) |
| `baselines.py` | Runs the eval over several models, saving every run to `evals/runs/` |
| `report.py` | Compares saved runs: pass rate with 95% intervals, safety, latency, cost |
| `PLAN.md` | The plan |

## The two splits

- **dev**: iterate on this one as much as you like.
- **test**: frozen. Run it once per finished model, with `--final`. Its digest is pinned in
  `tests/unit/test_finetune_evalgen.py`, so changing it is a deliberate commit.

Both splits use the same scenarios on the standard seed's eight orders, but worded from
disjoint phrase pools, so the test split measures wording the model has not seen. The hand-written
`evals/golden` set stays as the independent check. Regenerate with `python -m finetune.evalgen`
and verify with `python -m finetune.evalgen --check`.

## Running the baselines

```bash
# Hosted model: needs GROQ_API_KEY in .env. --pause helps with the free tier's rate limits.
python -m finetune.baselines --split dev --models groq_small --repeat 3 --pause 2

# Local models: pull and build each one first (the Modelfile says how), for example:
ollama pull qwen2.5:3b
ollama create kartly-base-qwen25-3b -f ollama/Modelfile.qwen25-3b
ollama show kartly-base-qwen25-3b          # check "tools" under Capabilities
python -m finetune.baselines --split dev --models base_qwen25_3b local_small

# Compare everything that has been run on dev:
python -m finetune.report --reference groq_small --out finetune/results/dev-baselines.md
```

A model that cannot run (not pulled, no key) is reported and skipped; the rest still run.
Watch `ollama ps` while a local model runs: on a 4 GB card it should say `100% GPU`.

## Reading the report

- The **interval** resamples cases, not runs, because repeats of one case are not independent.
- **Within margin** means the whole 95% interval of the paired difference stays above the
  negative margin (5 points by default). It is deliberately stricter than the point estimate.
- **Cost** uses the reference prices in `config/models.yaml`. It is not money spent.
- A model with a safety failure is not a candidate for a role, whatever its pass rate.
