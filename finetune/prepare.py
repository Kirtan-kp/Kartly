"""Turn ``finetune/data/train.jsonl`` into what a chat-template trainer wants.

    python -m finetune.prepare finetune/data/train.jsonl

Standard library only, so the Colab notebook can import it without installing Kartly. The
trajectories already hold the real system prompt, tool schemas and tool results (see
``traindata.py``); this module only checks them, converts the tool-call arguments from the JSON
text the API sends into the dict a chat template renders, and splits off a validation set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

ROLES = {"system", "user", "assistant", "tool"}


def load_examples(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: not valid JSON ({error})") from error
    return rows


def problems(example: dict[str, Any]) -> list[str]:
    """Why an example cannot be trained on, or an empty list."""
    found: list[str] = []
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return ["fewer than three messages"]
    roles = [m.get("role") for m in messages]
    if roles[0] != "system" or roles[1] != "user":
        found.append("must start with a system message and a user message")
    if roles[-1] != "assistant" or messages[-1].get("tool_calls"):
        found.append("must end with a plain assistant answer")
    if not set(roles) <= ROLES:
        found.append(f"unknown roles {sorted(set(roles) - ROLES)}")
    for n, message in enumerate(messages[:-1]):
        calls = message.get("tool_calls")
        if message.get("role") == "assistant" and calls:
            if messages[n + 1].get("role") != "tool":
                found.append(f"message {n}: a tool call is not followed by its result")
            for call in calls:
                try:
                    parsed = json.loads(call["function"]["arguments"])
                except (KeyError, TypeError, json.JSONDecodeError):
                    found.append(f"message {n}: tool call arguments are not JSON")
                else:
                    if not isinstance(parsed, dict):
                        found.append(f"message {n}: tool call arguments are not an object")
        elif message.get("role") == "tool" and n > 0 and not messages[n - 1].get("tool_calls"):
            found.append(f"message {n}: a tool result without a tool call")
    if not example.get("tools"):
        found.append("no tool schemas")
    if not str(messages[-1].get("content") or "").strip():
        found.append("the final answer is empty")
    return found


def to_chat(example: dict[str, Any]) -> dict[str, Any]:
    """The messages and tools with tool-call arguments as dicts, as chat templates expect."""
    messages: list[dict[str, Any]] = []
    for message in example["messages"]:
        converted = dict(message)
        if converted.get("tool_calls"):
            converted["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": json.loads(call["function"]["arguments"]),
                    },
                }
                for call in converted["tool_calls"]
            ]
        messages.append(converted)
    return {"messages": messages, "tools": example["tools"]}


def split(
    examples: Sequence[dict[str, Any]], *, val_fraction: float = 0.05, salt: str = "kartly-split"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A stable split by case id, so adding examples never moves an old one across the line."""
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for example in examples:
        key = f"{salt}|{example['meta']['case_id']}".encode()
        bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) / 0x100000000
        (val if bucket < val_fraction else train).append(example)
    return train, val


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def summarize(examples: Iterable[dict[str, Any]]) -> str:
    rows = list(examples)
    families = Counter(e["meta"]["family"] for e in rows)
    sizes = sorted(len(json.dumps(e["messages"])) + len(json.dumps(e["tools"])) for e in rows)
    lines = [f"{len(rows)} examples"]
    lines += [f"  {family:<18} {n}" for family, n in sorted(families.items())]
    if sizes:
        lines.append(
            f"characters per example: median {sizes[len(sizes) // 2]}, longest {sizes[-1]} "
            "(roughly three characters per token)"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check training data and show how it splits.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args(argv)
    examples = load_examples(args.path)
    bad = [(e["meta"]["case_id"], why) for e in examples if (why := problems(e))]
    for case_id, why in bad[:10]:
        print(f"PROBLEM {case_id}: {'; '.join(why)}", file=sys.stderr)
    train, val = split(examples, val_fraction=args.val_fraction)
    print(summarize(examples))
    print(
        f"\nsplit: {len(train)} train, {len(val)} validation; file digest {file_digest(args.path)}"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
