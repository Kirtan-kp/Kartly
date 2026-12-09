"""Write an Ollama Modelfile for the fine-tuned model that reuses the base model's template.

    python -m finetune.make_modelfile --gguf ./kartly-qwen25-1.5b-q4_k_m.gguf

Training renders conversations with the Hugging Face chat template; Ollama renders them at
inference with its own template. Copying the base model's template, stop words and parameters
(``ollama show --modelfile``) and changing only where the weights come from keeps inference
exactly as it was for the base model, so the eval measures the training, not a template change.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

DEFAULT_BASE = "kartly-base-qwen25-1.5b"
DEFAULT_OUT = Path("ollama/Modelfile.ft-qwen25-1.5b")


def rewrite_modelfile(text: str, gguf: str) -> str:
    """The Modelfile with its weights replaced by ``gguf``; everything else is kept."""
    kept: list[str] = []
    inside_block = False
    for line in text.splitlines():
        if not inside_block and (line.startswith("FROM ") or line.startswith("ADAPTER ")):
            continue
        if line.count('"""') % 2 == 1:
            inside_block = not inside_block
        kept.append(line)
    header = [
        "# Fine-tuned qwen2.5:1.5b for Kartly's easy tier (finetune/PLAN.md).",
        "# Template, stop words and parameters are copied from the base model's Modelfile.",
        f"FROM {gguf}",
    ]
    return "\n".join([*header, *kept]).rstrip() + "\n"


def show_modelfile(base: str) -> str:
    done = subprocess.run(
        ["ollama", "show", base, "--modelfile"], capture_output=True, text=True, check=True
    )
    return done.stdout


def main(argv: Sequence[str] | None = None, show: Callable[[str], str] = show_modelfile) -> int:
    parser = argparse.ArgumentParser(description="Modelfile for the fine-tuned model.")
    parser.add_argument(
        "--gguf", required=True, help="path to the .gguf, relative to the Modelfile"
    )
    parser.add_argument("--base", default=DEFAULT_BASE, help="the base model, already built")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        base_text = show(args.base)
    except (OSError, subprocess.CalledProcessError) as error:
        print(
            f"error: could not read the base Modelfile with `ollama show`: {error}", file=sys.stderr
        )
        return 2
    if "TEMPLATE" not in base_text:
        print(f"error: {args.base} has no TEMPLATE; is it the built model?", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rewrite_modelfile(base_text, args.gguf), encoding="utf-8")
    print(f"wrote {args.out}. Next:\n  ollama create kartly-ft-qwen25-1.5b -f {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
