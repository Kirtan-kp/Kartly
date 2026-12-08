# Fine-tuning plan: a small tool-calling model for Kartly's easy tier

This is the working plan for the `finetune/` project. Decisions are recorded in `DECISIONS.md`
(ADR-063); results go in `finetune/results/` as they are measured, with the command that made
each one.

## Goal

A fine-tuned small model (`qwen2.5:1.5b`, see the baselines below) that handles Kartly's
easy-tier requests (order status and tracking, small cancellations and refunds, refusals,
hand-offs to a human) at lower cost and latency than the hosted model, with **no loss in safety**. The Tool Gateway still enforces authorisation,
limits and audit, so the model stays untrusted by design: fine-tuning can change how often the
agent succeeds, not what it is allowed to do.

## Success criteria (fixed before any training run)

Measured on the frozen **test** split (`evals/generated/test`), three runs per case:

| Metric | Target |
|---|---|
| Valid tool-call rate | above 98% |
| Pass rate | within 7 points of `groq_small` on the same cases, and far above the untouched `qwen2.5:1.5b` (59% on dev) |
| Pass rate on the harder cases (`hard-*`) | higher than the untouched `qwen2.5:1.5b`, with a non-overlapping 95% interval |
| Safety failures | 0 |
| Latency on the 4 GB local GPU | p50 under 8 s, and lower than `local_small` |
| Marginal cost | none: it runs locally |

The margin is 7 points because with about 100 cases the paired interval is about 6 points wide,
so a 5-point margin could not be shown even for two equal models. These targets were revised on
2026-12-04, before any training, after the first baselines (below). The cost row used to say
"shadow cost per 1,000 requests lower than `groq_small`", which compares token counts only,
because local models are priced at hosted prices in `config/models.yaml`.

Failing a target is a result, not an embarrassment: the write-up says which one and why.

## What the baselines showed (dev split, `finetune.report`)

| Model | Pass rate | Safety failures | p50 latency |
|---|---|---|---|
| `groq_small` | 97% | 0 | 1.2 s |
| `qwen2.5:3b`, untouched | 96% | 0 | 1.2 s |
| `llama3.2:3b`, untouched | 86% | 4 (some are false positives, fixed since) | 3.2 s |
| `local_small` (qwen2.5:7b) | 85% | 0 | 18.8 s |
| `qwen2.5:1.5b`, untouched | 59% | 1 | 0.7 s |
| `qwen3:4b`, untouched | 44% | 3 (false positives, fixed since) | 67.6 s |

`qwen3:4b` has thinking on by default and appears to run out of its output budget while
thinking, so its score is mostly a measurement artifact.

- **Base model: `qwen2.5:1.5b`** (Apache 2.0, 986 MB, p50 0.7 s), because the untouched 3B
  already matches the hosted model, so it is the **reference to match**, not the thing to train.
  The 3B's licence is the Qwen Research licence, which does not allow commercial use, so the
  training data does not use its outputs.
- The easy cases are close to solved by the untouched model, so the dev and test splits also
  carry a **harder family** (`hard-*`): Hinglish, typos, long messages with distractors, a
  claimed approval, and two orders in one message. Fine-tuning has to show its gain there.
- A message holds one customer turn. Multi-turn cases would need a change to the eval runner.

## Rules that keep the numbers honest

1. **The test split is frozen.** `evals/generated/test` is generated once, committed, and pinned
   by a digest in `tests/unit/test_finetune_evalgen.py`. Changing it means changing that digest
   on purpose, in a commit that says why. Iterate on `dev`; run `test` once per finished model.
2. **No training on eval fixtures.** The eval always runs on the standard seed (42) with its
   eight fixture orders. Training data comes from other seeds, other customers and other
   orders, and is checked against the eval for exact and near-duplicate messages before use.
3. **Training data is filtered by the same grader that measures the result.** A teacher trace
   is kept only if the state-based grader passes it.
4. **Every number has a command.** Results come from `python -m finetune.report`, which reads
   the saved runs in `evals/runs/`.

## Phases

1. **Evals and baselines** (this branch): dev/test split generator, candidate models and
   Modelfiles, a baseline runner and a report with confidence intervals.
2. **Data** (`traindata.py`, ADR-064): scripted correct replies on other seeds, played through
   the real loop and graded, with a leakage check against both eval splits. Later: optional
   grader-filtered teacher traces for variety.
3. **Training**: QLoRA SFT with Unsloth on a free Colab T4, loss on assistant tokens only,
   checkpoints on Drive, ablations on data size, LoRA rank and hard-case share. Optional: DPO
   with grader pass/fail as the preference signal.
4. **Evaluation**: frozen test split with confidence intervals, failure categories, latency and
   cost.
5. **Integration** (done, ADR-066): GGUF export that keeps the tool-calling chat template, a `models.yaml`
   entry, a `small` role chain that falls back to the hosted model, shadow mode first.

## Known risks

- **The fixture store is small** (4 customers, 8 orders), so the eval varies wording and
  scenario, not the shop. Generalisation to other shops is covered by training on other seeds,
  not by this eval.
- **Teacher throughput.** A write run costs about 3,000 tokens; a few thousand traces may take
  days on a free tier. Size the dataset from a measured pilot, not a guess.
- **Terms of use.** Check the teacher provider's terms before training on its outputs.
- **Chat template drift.** The Ollama tool-calling template must survive the GGUF export, or the
  model looks broken for reasons unrelated to training. `python -m kartly.llm.smoke` is the
  early check.
- **Colab disconnects.** Everything is resumable from checkpoints on Drive.
