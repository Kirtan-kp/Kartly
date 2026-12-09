"""Run the eval over several models, one after another, and save every run.

    python -m finetune.baselines --split dev --models groq_small local_small base_qwen25_3b
    python -m finetune.baselines --split test --final --models my_finetuned_model

It calls the real eval CLI (``python -m kartly.evals``) for each model, so the runs are exactly
what that command would write to ``evals/runs/`` and can be reported with ``finetune.report``.
A model that cannot run (not pulled, no API key) is reported and skipped; the others still run.

The frozen test split is for finished models only (ADR-063), so it needs ``--final``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from kartly.evals import cli

SPLIT_DIRS = {
    "dev": Path("evals/generated/dev"),
    "test": Path("evals/generated/test"),
    "golden": Path("evals/golden"),
}
DEFAULT_MODELS = (
    "groq_small", "local_small", "base_qwen25_3b", "base_qwen25_15b", "base_qwen25_05b",
    "base_llama32_3b", "base_qwen3_4b", "ft_qwen25_15b",
)  # fmt: skip

RAN_OK, RAN_WITH_FAILURES, COULD_NOT_RUN = 0, 1, 2


def build_args(
    model: str, split: str, *, repeat: int, pause: float, out: str, config: str | None
) -> list[str]:
    """The eval CLI arguments for one model on one split."""
    args = [
        "--model", model,
        "--cases", str(SPLIT_DIRS[split]),
        "--repeat", str(repeat),
        "--pause", str(pause),
        "--out", out,
        "--note", f"baseline split={split} repeat={repeat}",
    ]  # fmt: skip
    if config:
        args += ["--config", config]
    return args


def run_models(
    models: Sequence[str],
    split: str,
    *,
    repeat: int = 3,
    pause: float = 0.0,
    out: str = "evals/runs",
    config: str | None = None,
    runner: Callable[[list[str]], int] = cli.main,
) -> dict[str, int]:
    """Exit code of the eval CLI per model; one failing model does not stop the rest."""
    codes: dict[str, int] = {}
    for model in models:
        print(f"\n=== {model} on {split} (x{repeat}) ===", flush=True)
        try:
            codes[model] = runner(
                build_args(model, split, repeat=repeat, pause=pause, out=out, config=config)
            )
        except KeyboardInterrupt:
            print(
                f"\ninterrupted during {model}: its partial results are NOT saved, because the "
                "eval saves a run only when a model's whole suite finishes. Models that finished "
                "earlier in this batch are saved.",
                file=sys.stderr,
            )
            raise
    return codes


def describe(codes: dict[str, int]) -> str:
    labels = {
        RAN_OK: "ran, every case passed",
        RAN_WITH_FAILURES: "ran, some cases failed or errored (expected for a baseline)",
        COULD_NOT_RUN: "COULD NOT RUN (see the error above)",
    }
    return "\n".join(f"  {m:<20} {labels.get(c, f'exit code {c}')}" for m, c in codes.items())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the eval over several models.")
    parser.add_argument("--split", choices=sorted(SPLIT_DIRS), default="dev")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), metavar="MODEL")
    parser.add_argument("--repeat", type=int, default=3, help="runs per case (default 3)")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between runs")
    parser.add_argument("--out", default="evals/runs")
    parser.add_argument("--config", help="path to models.yaml")
    parser.add_argument(
        "--final",
        action="store_true",
        help="required for the frozen test split: run it once per finished model (ADR-063)",
    )
    args = parser.parse_args(argv)

    if args.split == "test" and not args.final:
        print(
            "error: the test split is frozen and is run once per finished model. "
            "Use --split dev while iterating, or add --final to run the test split.",
            file=sys.stderr,
        )
        return 2
    if args.repeat < 1 or args.pause < 0:
        print("error: --repeat must be at least 1 and --pause cannot be negative", file=sys.stderr)
        return 2

    codes = run_models(
        args.models, args.split, repeat=args.repeat, pause=args.pause, out=args.out,
        config=args.config,
    )  # fmt: skip
    print("\nSummary of this batch:\n" + describe(codes))
    print(f"\nCompare the runs with:  python -m finetune.report --cases {SPLIT_DIRS[args.split]}")
    return 2 if any(c == COULD_NOT_RUN for c in codes.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
