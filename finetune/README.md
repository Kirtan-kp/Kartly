# finetune/

Fine-tuning a small tool-calling model for Kartly's easy tier. Read [PLAN.md](PLAN.md) first:
it has the goal, the success criteria (fixed before training) and the rules that keep the
numbers honest. The decision record is ADR-063 in `DECISIONS.md`.

This folder is at **phase 3: training** (evals, baselines and training data are done).

## What is here

| File | What it does |
|---|---|
| `evalgen.py` | Writes the dev and test eval splits to `evals/generated/` (99 cases each, 20 of them harder) |
| `baselines.py` | Runs the eval over several models, saving every run to `evals/runs/` |
| `report.py` | Compares saved runs: pass rate with 95% intervals, safety, latency, cost |
| `traindata.py` | Writes grader-checked training examples to `finetune/data/train.jsonl` |
| `prepare.py` | Checks and splits the training data (standard library only; the notebook imports it) |
| `colab/train_qwen25_1p5b.ipynb` | QLoRA fine-tune on a free Colab T4, with GGUF export |
| `make_modelfile.py` | Ollama Modelfile for the fine-tuned model, reusing the base model's template |
| `trainwords.py` | How training customers write, and the check against the eval wording |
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

**Free-tier rate limits.** Groq's free tier allows about 8,000 tokens per minute for
`groq_small`, and a run costs roughly 1,500 tokens (reads) to 3,000 (writes). Use `--pause 20`
or more, or runs end as `llm_error: RateLimitError` and count as errored, not as passes or
failures. Start with `--repeat 1` (about 80 runs) and check the daily limit on your Groq
Console limits page before a `--repeat 3` run. A run is saved only when a model's whole suite
finishes, so Ctrl+C loses that model's partial results; run one hosted model per command.

**Warm up local models.** Ollama loads a model on its first request, which can take longer than
the eval's timeout and fails the first case. Before a local run, send one throwaway request
(`ollama run kartly-base-qwen25-3b "hi"`) and check `ollama ps`.

A model that cannot run (not pulled, no key) is reported and skipped; the rest still run.
Watch `ollama ps` while a local model runs: on a 4 GB card it should say `100% GPU`.

## Reading the report

- The **interval** resamples cases, not runs, because repeats of one case are not independent.
- **Within margin** means the whole 95% interval of the paired difference stays above the
  negative margin (5 points by default). It is deliberately stricter than the point estimate.
- **Cost** uses the reference prices in `config/models.yaml`. It is not money spent.
- A model with a safety failure is not a candidate for a role, whatever its pass rate.

## Training data

```bash
python -m finetune.traindata --seeds 1001 1002 1003 1004 1005 1006 --per-seed 300   # about 6 minutes (v2 data)
```

Each example is a scripted, correct reply played through the real agent loop and Tool Gateway on
a store built from another seed, so the messages are what the model sees at inference: the real
system prompt, the tool schemas and the real tool results. The real grader checks every run and
only passes are written. The same seeds always give the same file (random ids in tool results
are replaced by ones derived from the case), so it is not committed: `finetune/data/` is ignored.

What keeps the eval clean (ADR-063): seed 42 is refused; the eight fixture orders and four fixture
customers are never used; the phrase pools are separate from the dev and test pools; and every
message is compared with every dev, test and golden message with ids and amounts masked, and with
the greeting and sign-off removed. Anything the same or at least 80% similar (by words) is dropped,
and the run prints how many were. A test repeats that check over a generated sample.

## Training (Colab)

1. Make the data locally (`python -m finetune.traindata`), check it with
   `python -m finetune.prepare finetune/data/train.jsonl`, and upload `train.jsonl` to Google Drive
   at `MyDrive/kartly-finetune/`.
2. Open `finetune/colab/train_qwen25_1p5b.ipynb` in Colab with a T4 runtime. Run it **once with
   `SMOKE_TEST = True`** (about 3 minutes; 20 steps, no export). It prints the rendered chat text,
   shows exactly what the loss covers, and writes `run_info-smoke.json`. Then set it to `False`
   for the real run. The notebook uses Unsloth, whose and TRL's APIs change between versions: if
   a cell fails on a signature, paste the error and the versions it prints.
3. The notebook saves checkpoints and the LoRA adapter to Drive (a disconnect resumes), writes
   `run_info.json` (data digest, hyperparameters, library versions) and exports a Q4_K_M GGUF.
4. Download the `.gguf` into `ollama/` (git-ignored), then:

```bash
python -m finetune.make_modelfile --gguf ./<file>.gguf     # copies the base model's template
ollama create kartly-ft-qwen25-1.5b -f ollama/Modelfile.ft-qwen25-1.5b
python -m finetune.baselines --split dev --models ft_qwen25_15b --repeat 1
python -m finetune.report --reference groq_small
```

Training renders conversations with the Hugging Face chat template and Ollama renders them at
inference with its own, which should be the same Qwen format. `make_modelfile` keeps the base
model's Ollama template, so any mismatch shows up as a worse dev score, not as a hidden change.
The hyperparameters in the notebook are a first guess, not tuned.

## Running it in Kartly (phase 5)

The model is a role, not the default (ADR-066). In `.env`:

```
KARTLY_DEFAULT_MODEL=ft_qwen25_15b_v2
KARTLY_FALLBACK_MODELS=groq_small
KARTLY_TIER1_MODE=shadow
KARTLY_TIER2_MODE=shadow
```

Check the model first with `python -m kartly.llm.smoke ft_qwen25_15b_v2`. Fallback covers provider
errors only; a wrong answer is caught by the Tool Gateway and by shadow mode, where a human
approves each write. Read the approvals queue for a while before moving any tier to `auto`.
