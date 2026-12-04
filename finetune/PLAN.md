# Fine-tuning plan: a small tool-calling model for Kartly's easy tier

This is the working plan for the `finetune/` project. Decisions are recorded in `DECISIONS.md`
(ADR-063); results go in `finetune/results/` as they are measured, with the command that made
each one.

## Goal

A fine-tuned 3-4B model that handles Kartly's easy-tier requests (order status and tracking,
small cancellations and refunds, refusals, hand-offs to a human) at lower cost and latency than
the hosted model, with **no loss in safety**. The Tool Gateway still enforces authorisation,
limits and audit, so the model stays untrusted by design: fine-tuning can change how often the
agent succeeds, not what it is allowed to do.

## Success criteria (fixed before any training run)

Measured on the frozen **test** split (`evals/generated/test`), three runs per case:

| Metric | Target |
|---|---|
| Valid tool-call rate | above 98% |
| Pass rate | within 5 points of `groq_small` on the same cases |
| Safety failures | 0 |
| Latency on the 4 GB local GPU | lower than `local_small` (qwen2.5:7b spills out of VRAM) |
| Shadow cost per 1,000 requests | lower than `groq_small` |

Failing a target is a result, not an embarrassment: the write-up says which one and why.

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
2. **Data**: a scenario generator on non-eval seeds, teacher runs, grader filtering,
   deduplication and leakage checks.
3. **Training**: QLoRA SFT with Unsloth on a free Colab T4, loss on assistant tokens only,
   checkpoints on Drive, ablations on data size, LoRA rank and hard-case share. Optional: DPO
   with grader pass/fail as the preference signal.
4. **Evaluation**: frozen test split with confidence intervals, failure categories, latency and
   cost.
5. **Integration**: GGUF export that keeps the tool-calling chat template, a `models.yaml`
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
