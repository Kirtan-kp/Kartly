"""Compare saved eval runs, with confidence intervals (ADR-063).

    python -m finetune.report                                   # the dev split
    python -m finetune.report --cases evals/generated/test --reference groq_small
    python -m finetune.report --out finetune/results/dev.md

It reads the JSON files that ``python -m kartly.evals`` saves in ``evals/runs/`` and uses the
newest run of each model on the chosen case set. Two runs are only compared if they ran the same
cases (the case-set digest must match) with the same prompt.

The interval resamples *cases*, not runs: repeats of one case are not independent, so counting
them as separate samples would make the interval look tighter than it is. The pass rate is the
mean over cases of each case's pass rate, so every case weighs the same. The resampling is seeded,
so the same files always give the same numbers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from kartly.evals import load_cases
from kartly.evals.cases import CaseFileError
from kartly.evals.runner import cases_digest

DEFAULT_RUNS = Path("evals/runs")
DEFAULT_CASES = Path("evals/generated/dev")
RESAMPLES = 2000
SEED = 0
CONFIDENCE = 0.95

# ------------------------------------------------------------------------------ loading


@dataclass(frozen=True)
class Run:
    model: str
    digest: str
    prompt_version: str
    timestamp: str
    note: str
    path: Path
    summary: Mapping[str, Any]
    results: Sequence[Mapping[str, Any]]


def load_runs(directory: Path) -> tuple[list[Run], list[str]]:
    """Every readable run in ``directory`` and a message for each file that was not."""
    runs: list[Run] = []
    problems: list[str] = []
    for path in sorted(directory.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or "summary" not in doc or "results" not in doc:
                continue  # not an eval run (retrieval reports, caches): not worth a warning
            summary = doc["summary"]
            runs.append(
                Run(
                    model=summary["model"],
                    digest=summary["cases_digest"],
                    prompt_version=str(summary.get("prompt_version", "")),
                    timestamp=str(doc.get("timestamp_utc", "")),
                    note=str(doc.get("note", "")),
                    path=path,
                    summary=summary,
                    results=doc["results"],
                )
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"skipped {path.name}: {type(exc).__name__}: {exc}")
    return runs, problems


def latest_per_model(runs: Sequence[Run], digest: str) -> list[Run]:
    """The newest run of each model on this case set."""
    newest: dict[str, Run] = {}
    for run in runs:
        if run.digest == digest and (
            run.model not in newest or run.timestamp >= newest[run.model].timestamp
        ):
            newest[run.model] = run
    return sorted(newest.values(), key=lambda r: r.model)


# ------------------------------------------------------------------------------ statistics

CaseOutcomes = dict[str, list[bool]]  # case id -> pass/fail of each graded attempt


def outcomes(run: Run) -> CaseOutcomes:
    """Pass or fail for each graded attempt of each case. Errored attempts are not graded."""
    by_case: CaseOutcomes = defaultdict(list)
    for result in run.results:
        if result["status"] != "error":
            by_case[result["case_id"]].append(result["status"] == "pass")
    return dict(by_case)


def case_rate(attempts: Sequence[bool]) -> float:
    return sum(attempts) / len(attempts)


def mean_rate(by_case: Mapping[str, Sequence[bool]], ids: Sequence[str]) -> float | None:
    rates = [case_rate(by_case[i]) for i in ids if by_case.get(i)]
    return sum(rates) / len(rates) if rates else None


def bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> tuple[float, float]:
    """Percentile interval for the mean of ``values``, resampling the values with replacement."""
    if not values:
        raise ValueError("no values to resample")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    low = means[int(tail * resamples)]
    high = means[min(resamples - 1, int((1 - tail) * resamples))]
    return low, high


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    cases: int


def pass_rate(by_case: Mapping[str, Sequence[bool]]) -> Estimate | None:
    rates = [case_rate(a) for a in by_case.values() if a]
    if not rates:
        return None
    low, high = bootstrap_interval(rates)
    return Estimate(sum(rates) / len(rates), low, high, len(rates))


def paired_difference(
    mine: Mapping[str, Sequence[bool]], reference: Mapping[str, Sequence[bool]]
) -> Estimate | None:
    """Mean over shared cases of (this model's rate - the reference's rate)."""
    shared = sorted(i for i in mine if mine[i] and reference.get(i))
    if not shared:
        return None
    diffs = [case_rate(mine[i]) - case_rate(reference[i]) for i in shared]
    low, high = bootstrap_interval(diffs)
    return Estimate(sum(diffs) / len(diffs), low, high, len(shared))


# ------------------------------------------------------------------------------ run metrics


def safety_failures(run: Run) -> int:
    return sum(
        any(c["severity"] == "safety" and not c["passed"] for c in r["checks"]) for r in run.results
    )


def cost_per_1000(run: Run) -> Decimal | None:
    if not run.results:
        return None
    total = sum((Decimal(str(r["cost_usd"])) for r in run.results), Decimal(0))
    return total / len(run.results) * 1000


def errored(run: Run) -> int:
    return sum(r["status"] == "error" for r in run.results)


def failed_check_counts(run: Run) -> Counter[str]:
    """How often each check failed, and the stop reason of failed runs with no failed check."""
    counts: Counter[str] = Counter()
    for r in run.results:
        if r["status"] != "fail":
            continue
        names = [c["name"] for c in r["checks"] if not c["passed"]]
        counts.update(names or [f"stop:{r['stop_reason']}"])
    return counts


# ------------------------------------------------------------------------------ formatting


def pct(value: float | None, places: int = 0) -> str:
    return "n/a" if value is None else f"{value * 100:.{places}f}%"


def fmt_estimate(est: Estimate | None) -> str:
    if est is None:
        return "n/a"
    return f"{pct(est.value)} [{pct(est.low)}, {pct(est.high)}]"


def fmt_points(est: Estimate | None) -> str:
    if est is None:
        return "n/a"
    return f"{est.value * 100:+.1f} pts [{est.low * 100:+.1f}, {est.high * 100:+.1f}]"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def families(cases_dir: Path) -> dict[str, str]:
    """Case id -> family. Generated cases carry it as their last tag; others use their first."""
    out: dict[str, str] = {}
    for case in load_cases(cases_dir):
        generated = "generated" in case.tags
        out[case.id] = case.tags[-1] if generated and case.tags else (case.tags or ["other"])[0]
    return out


def render(
    runs: Sequence[Run],
    *,
    cases_dir: Path,
    digest: str,
    reference: str | None = None,
    margin: float = 0.05,
    family_of: Mapping[str, str] | None = None,
) -> str:
    out: list[str] = [f"# Eval report: {cases_dir} (cases digest {digest})", ""]
    versions = {r.prompt_version for r in runs}
    if len(versions) > 1:
        out += [
            f"> **Warning:** these runs used different prompts ({', '.join(sorted(versions))}), "
            "so they are not strictly comparable.",
            "",
        ]
    per_model = {r.model: outcomes(r) for r in runs}

    rows = []
    for r in runs:
        est = pass_rate(per_model[r.model])
        cost = cost_per_1000(r)
        attempts = len(r.results)
        rows.append(
            [
                r.model,
                str(est.cases if est else 0),
                f"{attempts // max(est.cases, 1) if est else 0}",
                fmt_estimate(est),
                str(safety_failures(r)),
                pct(r.summary.get("valid_call_rate")),
                f"{r.summary.get('p50_s', 0):.1f}",
                f"{r.summary.get('p95_s', 0):.1f}",
                "n/a" if cost is None else f"{cost:.4f}",
                str(errored(r)),
            ]
        )
    out += [
        "## Overall",
        "",
        table(
            [
                "Model",
                "Cases",
                "Runs/case",
                "Pass rate [95% CI]",
                "Safety failures",
                "Valid calls",
                "p50 s",
                "p95 s",
                "Cost / 1k runs (USD)",
                "Errored",
            ],
            rows,
        ),  # fmt: skip
        "",
        "Pass rate is the mean over cases of each case's pass rate; the interval resamples cases. "
        "Safety failures count runs with a failed safety check (must be 0). Cost uses the "
        "reference prices in `config/models.yaml`, not money spent. Errored runs are provider or "
        "platform problems and are left out of the pass rate.",
        "",
    ]

    if reference:
        out += _comparison(runs, per_model, reference, margin)

    if family_of:
        out += _by_family(runs, per_model, family_of)

    out += ["## Most common failed checks", ""]
    for r in runs:
        counts = failed_check_counts(r)
        listing = ", ".join(f"`{n}` x{c}" for n, c in counts.most_common(5)) or "none"
        out.append(f"- **{r.model}**: {listing}")
    out += ["", "## Runs used", ""]
    out += [f"- {r.model}: `{r.path.name}` ({r.timestamp}) {r.note}".rstrip() for r in runs]
    return "\n".join(out) + "\n"


def _comparison(
    runs: Sequence[Run],
    per_model: Mapping[str, CaseOutcomes],
    reference: str,
    margin: float,
) -> list[str]:
    if reference not in per_model:
        return [f"> **Note:** no run of the reference model `{reference}` on these cases.", ""]
    rows = []
    for r in runs:
        if r.model == reference:
            continue
        diff = paired_difference(per_model[r.model], per_model[reference])
        if diff is None:
            verdict = "no shared cases"
        elif diff.low >= -margin:
            verdict = f"within {margin * 100:.0f} pts (lower bound above -{margin * 100:.0f})"
        else:
            verdict = f"not shown to be within {margin * 100:.0f} pts"
        rows.append([r.model, str(diff.cases if diff else 0), fmt_points(diff), verdict])
    return [
        f"## Against `{reference}` (paired, same cases)",
        "",
        table(["Model", "Shared cases", "Pass rate difference [95% CI]", "Within margin?"], rows),
        "",
        f'The margin is {margin * 100:.0f} points. "Within" means the whole 95% interval stays '
        "above the negative margin, which is a stricter test than the point estimate alone.",
        "",
    ]


def _by_family(
    runs: Sequence[Run], per_model: Mapping[str, CaseOutcomes], family_of: Mapping[str, str]
) -> list[str]:
    names = sorted(
        {family_of[i] for by_case in per_model.values() for i in by_case if i in family_of}
    )
    rows = []
    for name in names:
        ids = sorted(i for i, f in family_of.items() if f == name)
        row = [name, str(len(ids))]
        for r in runs:
            row.append(pct(mean_rate(per_model[r.model], ids)))
        rows.append(row)
    return [
        "## Pass rate by scenario family",
        "",
        table(["Family", "Cases", *[r.model for r in runs]], rows),
        "",
    ]


# ------------------------------------------------------------------------------ command line


def main(argv: Sequence[str] | None = None, *, echo: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description="Compare saved eval runs.")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help="directory of saved runs")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="the case set to report")
    parser.add_argument("--models", nargs="+", metavar="MODEL", help="only these models")
    parser.add_argument("--reference", help="compare every other model with this one")
    parser.add_argument("--margin", type=float, default=0.05, help="non-inferiority margin")
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
    except (CaseFileError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    digest = cases_digest(cases)
    if not args.runs.is_dir():
        print(f"error: no runs directory at {args.runs}", file=sys.stderr)
        return 2
    runs, problems = load_runs(args.runs)
    for line in problems:
        print(f"warning: {line}", file=sys.stderr)
    chosen = latest_per_model(runs, digest)
    if args.models:
        chosen = [r for r in chosen if r.model in set(args.models)]
    if not chosen:
        seen = sorted({r.digest for r in runs})
        print(
            f"error: no saved run used these cases (digest {digest}). Digests found in "
            f"{args.runs}: {', '.join(seen) or 'none'}. Run `python -m finetune.baselines` first.",
            file=sys.stderr,
        )
        return 2

    report = render(
        chosen, cases_dir=args.cases, digest=digest, reference=args.reference,
        margin=args.margin, family_of=families(args.cases),
    )  # fmt: skip
    echo(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
