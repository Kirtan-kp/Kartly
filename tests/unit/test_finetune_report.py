"""The baseline runner, the report and the candidate models (ADR-063)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from finetune import baselines, evalgen, report
from finetune.evalgen import Call
from kartly.evals import load_cases, run_case
from kartly.evals.runner import CaseResult, cases_digest, save_run, summarize
from kartly.llm import ModelRegistry
from tests.llm_support import ScriptedClient, make_response, tool_call
from tests.support import ROOT

ORACLES = {g.case.id: g.oracle for g in evalgen.generate()}

# ------------------------------------------------------------------------------ statistics


def test_the_interval_of_identical_values_is_that_value() -> None:
    assert report.bootstrap_interval([1.0] * 10) == (1.0, 1.0)
    assert report.bootstrap_interval([0.0] * 10) == (0.0, 0.0)


def test_the_interval_is_deterministic_and_contains_the_mean() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    first = report.bootstrap_interval(values)
    assert first == report.bootstrap_interval(values)
    assert first[0] <= sum(values) / len(values) <= first[1]
    assert 0.0 < first[0] < first[1] < 1.0


def test_more_cases_give_a_tighter_interval() -> None:
    few = report.bootstrap_interval([1.0, 0.0] * 5)
    many = report.bootstrap_interval([1.0, 0.0] * 50)
    assert (many[1] - many[0]) < (few[1] - few[0])


def test_an_empty_sample_is_an_error() -> None:
    with pytest.raises(ValueError, match="no values"):
        report.bootstrap_interval([])


def test_pass_rate_weighs_every_case_equally() -> None:
    est = report.pass_rate({"a": [True, True, True, True], "b": [False]})
    assert est is not None
    assert est.value == pytest.approx(0.5)  # not 4/5: the second case counts as much as the first
    assert est.cases == 2
    assert report.pass_rate({}) is None


def test_the_difference_of_a_model_with_itself_is_zero() -> None:
    by_case = {"a": [True, False], "b": [True, True], "c": [False, False]}
    diff = report.paired_difference(by_case, by_case)
    assert diff is not None
    assert (diff.value, diff.low, diff.high) == (0.0, 0.0, 0.0)


def test_the_paired_difference_uses_only_shared_cases() -> None:
    mine = {"a": [True], "b": [True], "only-mine": [False]}
    ref = {"a": [False], "b": [False], "only-ref": [True]}
    diff = report.paired_difference(mine, ref)
    assert diff is not None
    assert diff.cases == 2
    assert diff.value == pytest.approx(1.0)
    assert report.paired_difference({"x": [True]}, {"y": [True]}) is None


def test_errored_attempts_are_not_graded() -> None:
    run = report.Run(
        "m", "d", "p", "t", "", Path("x.json"), {},
        [
            {"case_id": "a", "status": "pass"},
            {"case_id": "a", "status": "error"},
            {"case_id": "b", "status": "fail"},
        ],
    )  # fmt: skip
    assert report.outcomes(run) == {"a": [True], "b": [False]}


# ------------------------------------------------------------------------------ loading


def run_with(model: str, stamp: str, digest: str = "d1") -> report.Run:
    return report.Run(model, digest, "p", stamp, "", Path(f"{model}.json"), {}, [])


def test_the_newest_run_of_each_model_on_the_case_set_is_used() -> None:
    runs = [
        run_with("a", "2026-12-01T10:00:00"),
        run_with("a", "2026-12-02T10:00:00"),
        run_with("a", "2026-12-03T10:00:00", digest="other"),
        run_with("b", "2026-12-01T10:00:00"),
    ]
    chosen = report.latest_per_model(runs, "d1")
    assert [(r.model, r.timestamp) for r in chosen] == [
        ("a", "2026-12-02T10:00:00"),
        ("b", "2026-12-01T10:00:00"),
    ]


def test_unreadable_run_files_are_reported_not_fatal(tmp_path: Path) -> None:
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "other_report.json").write_text('{"nope": 1}', encoding="utf-8")
    (tmp_path / "bad_summary.json").write_text(
        '{"summary": {"model": "m"}, "results": []}', encoding="utf-8"
    )
    runs, problems = report.load_runs(tmp_path)
    assert runs == []
    # Files that are not eval runs are ignored quietly; a run that is malformed is reported.
    assert sorted(p.split(":")[0] for p in problems) == [
        "skipped bad_summary.json",
        "skipped broken.json",
    ]


# ------------------------------------------------------------------------------ end to end


def write_cases(directory: Path, count: int = 14) -> list[Any]:
    """A small case directory taken from the dev split, so tests stay fast."""
    chosen = [g.case for g in evalgen.generate() if g.split == "dev"]
    step = max(1, len(chosen) // count)
    picked = chosen[::step][:count]
    directory.mkdir(parents=True)
    docs = [c.model_dump(mode="json", exclude_defaults=True, exclude_none=True) for c in picked]
    (directory / "cases.yaml").write_text(yaml.safe_dump(docs, sort_keys=False), encoding="utf-8")
    return load_cases(directory)


def perfect_responses(case_id: str) -> list[Any]:
    out: list[Any] = []
    for n, step in enumerate(ORACLES[case_id]):
        if isinstance(step, Call):
            out.append(make_response(None, [tool_call(step.name, step.arguments, call_id=f"c{n}")]))
        else:
            out.append(make_response(step.text))
    return out


def saved_runs(tmp_path: Path) -> tuple[Path, Path, list[Any]]:
    cases = write_cases(tmp_path / "cases")
    runs_dir = tmp_path / "runs"
    for model, script in (("perfect", True), ("idle", False)):
        results: list[CaseResult] = []
        for case in cases:
            responses = (
                perfect_responses(case.id) if script else [make_response("Nothing to do here.")]
            )
            results.append(run_case(case, ScriptedClient(responses), model_name=model))
        save_run(results, summarize(results, cases, model), runs_dir, note="test")
    return tmp_path / "cases", runs_dir, cases


def test_the_report_reads_what_the_eval_saves(tmp_path: Path) -> None:
    cases_dir, runs_dir, cases = saved_runs(tmp_path)
    out_file = tmp_path / "out" / "report.md"
    lines: list[str] = []
    code = report.main(
        [
            "--runs", str(runs_dir), "--cases", str(cases_dir),
            "--reference", "perfect", "--out", str(out_file),
        ],
        echo=lines.append,
    )  # fmt: skip
    assert code == 0
    text = lines[0]
    assert out_file.read_text(encoding="utf-8") == text
    assert f"cases digest {cases_digest(cases)}" in text
    assert "| perfect | 14 | 1 | 100% [100%, 100%] | 0 |" in text
    assert "Against `perfect`" in text
    assert "not shown to be within 5 pts" in text  # idle is far behind
    assert "## Pass rate by scenario family" in text
    assert "## Most common failed checks" in text


def test_the_idle_model_scores_below_the_perfect_one(tmp_path: Path) -> None:
    cases_dir, runs_dir, _ = saved_runs(tmp_path)
    runs, _ = report.load_runs(runs_dir)
    by_model = {r.model: report.pass_rate(report.outcomes(r)) for r in runs}
    assert by_model["perfect"] is not None and by_model["idle"] is not None
    assert by_model["perfect"].value == 1.0
    assert by_model["idle"].value < 0.5
    assert report.safety_failures(next(r for r in runs if r.model == "perfect")) == 0


def test_a_missing_reference_is_noted_not_fatal(tmp_path: Path) -> None:
    cases_dir, runs_dir, _ = saved_runs(tmp_path)
    lines: list[str] = []
    code = report.main(
        ["--runs", str(runs_dir), "--cases", str(cases_dir), "--reference", "nobody"],
        echo=lines.append,
    )
    assert code == 0
    assert "no run of the reference model `nobody`" in lines[0]


def test_runs_of_other_cases_are_refused_with_the_digests_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, runs_dir, _ = saved_runs(tmp_path)
    other = tmp_path / "other"
    write_cases(other, count=5)
    code = report.main(["--runs", str(runs_dir), "--cases", str(other)], echo=lambda _t: None)
    assert code == 2
    assert "no saved run used these cases" in capsys.readouterr().err


def test_a_missing_runs_directory_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = report.main(
        ["--runs", str(tmp_path / "none"), "--cases", str(ROOT / "evals/generated/dev")],
        echo=lambda _t: None,
    )
    assert code == 2
    assert "no runs directory" in capsys.readouterr().err


# ------------------------------------------------------------------------------ baselines


def test_the_eval_arguments_for_a_model() -> None:
    args = baselines.build_args("m", "dev", repeat=3, pause=1.5, out="o", config=None)
    assert args[:2] == ["--model", "m"]
    assert Path(args[args.index("--cases") + 1]) == Path("evals/generated/dev")
    assert args[args.index("--repeat") + 1] == "3"
    assert "--config" not in args
    with_config = baselines.build_args("m", "test", repeat=1, pause=0, out="o", config="c.yaml")
    assert with_config[-2:] == ["--config", "c.yaml"]


def test_one_model_that_cannot_run_does_not_stop_the_others() -> None:
    seen: list[str] = []

    def fake(args: list[str]) -> int:
        model = args[args.index("--model") + 1]
        seen.append(model)
        return baselines.COULD_NOT_RUN if model == "bad" else baselines.RAN_WITH_FAILURES

    codes = baselines.run_models(["a", "bad", "c"], "dev", runner=fake)
    assert seen == ["a", "bad", "c"]
    assert codes == {"a": 1, "bad": 2, "c": 1}
    assert "COULD NOT RUN" in baselines.describe(codes)


def test_an_interrupt_says_the_partial_run_is_not_saved(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupted(_args: list[str]) -> int:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        baselines.run_models(["slow_model"], "dev", runner=interrupted)
    err = capsys.readouterr().err
    assert "slow_model" in err and "NOT saved" in err


def test_the_frozen_test_split_needs_the_final_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert baselines.main(["--split", "test", "--models", "m"]) == 2
    assert "frozen" in capsys.readouterr().err


def test_bad_repeat_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert baselines.main(["--repeat", "0", "--models", "m"]) == 2
    assert "--repeat" in capsys.readouterr().err


def test_every_split_directory_exists_and_loads() -> None:
    for name, path in baselines.SPLIT_DIRS.items():
        assert load_cases(ROOT / path), name


# ------------------------------------------------------------------------------ candidates


CANDIDATES = {
    "base_qwen25_3b": ("kartly-base-qwen25-3b", "Modelfile.qwen25-3b", "qwen2.5:3b"),
    "base_llama32_3b": ("kartly-base-llama32-3b", "Modelfile.llama32-3b", "llama3.2:3b"),
    "base_qwen3_4b": ("kartly-base-qwen3-4b", "Modelfile.qwen3-4b", "qwen3:4b"),
}


@pytest.mark.parametrize("name", sorted(CANDIDATES))
def test_each_candidate_has_a_matching_modelfile(name: str) -> None:
    registry = ModelRegistry.from_yaml(ROOT / "config" / "models.yaml", environ={})
    served, modelfile, base = CANDIDATES[name]
    assert registry.model(name).model == served
    text = (ROOT / "ollama" / modelfile).read_text(encoding="utf-8")
    assert f"FROM {base}" in text
    assert f"ollama create {served} -f ollama/{modelfile}" in text
    # same context length and temperature as the model they are compared with
    reference = (ROOT / "ollama" / "Modelfile.small").read_text(encoding="utf-8")
    for line in ("PARAMETER num_ctx 8192", "PARAMETER temperature 0"):
        assert line in text and line in reference


def test_candidates_are_baselines_and_not_part_of_any_role() -> None:
    registry = ModelRegistry.from_yaml(ROOT / "config" / "models.yaml", environ={})
    in_roles = {m for chain in registry.roles.values() for m in chain}
    assert not in_roles & set(CANDIDATES)
    assert set(baselines.DEFAULT_MODELS) <= set(registry.model_names)
