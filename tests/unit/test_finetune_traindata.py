"""Training data (phase 2): grader-checked, free of eval fixtures, and clear of the eval wording."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from finetune import evalgen, traindata, trainwords
from finetune.evalgen import Say
from finetune.traindata import Builder, Example, Scenario, Stats
from kartly.evals import load_cases
from kartly.store.seed import FIXTURE_CUSTOMERS, FIXTURE_ORDER_IDS
from tests.support import ROOT

GENERATED = ROOT / "evals" / "generated"


@pytest.fixture(scope="module")
def built() -> tuple[list[Example], Stats]:
    return traindata.generate([1001], 90, eval_dir=GENERATED)


def user_message(example: Example) -> str:
    return str(next(m["content"] for m in example.messages if m["role"] == "user"))


# ------------------------------------------------------------------------------ the examples


def test_every_example_passed_the_real_grader(built: tuple[list[Example], Stats]) -> None:
    examples, stats = built
    assert stats.failed_grade == []
    assert len(examples) >= 70


def test_each_example_is_a_whole_conversation_ending_in_an_answer(
    built: tuple[list[Example], Stats],
) -> None:
    for example in built[0]:
        roles = [m["role"] for m in example.messages]
        assert roles[0] == "system" and roles[1] == "user" and roles[-1] == "assistant"
        assert set(roles) <= {"system", "user", "assistant", "tool"}
        # an assistant message that calls a tool is followed by that tool's result
        for n, message in enumerate(example.messages[:-1]):
            if message["role"] == "assistant" and message.get("tool_calls"):
                assert example.messages[n + 1]["role"] == "tool"
        assert example.messages[-1]["content"].strip()
        assert isinstance(example.tools, list) and example.tools
        assert example.meta["prompt_version"]


def test_the_system_prompt_and_tools_are_the_ones_the_agent_really_uses(
    built: tuple[list[Example], Stats],
) -> None:
    example = built[0][0]
    assert example.messages[0]["content"].startswith("You are the customer support assistant")
    names = {t["function"]["name"] for e in built[0] for t in e.tools}
    assert {"get_order", "get_tracking"} <= names
    assert {"cancel_order", "issue_refund"} <= names  # offered on the write scenarios


def test_no_eval_fixture_is_used(built: tuple[list[Example], Stats]) -> None:
    fixture_orders = set(FIXTURE_ORDER_IDS)
    fixture_customers = {c.id for c in FIXTURE_CUSTOMERS}
    for example in built[0]:
        assert example.meta["seed"] != traindata.EVAL_SEED
        assert not fixture_orders & set(re.findall(r"KRT-\d+", json.dumps(example.messages)))
        case_customer = example.meta["case_id"]
        assert case_customer.startswith("train-")
    for example in built[0]:
        system_and_user = [m["content"] for m in example.messages[:2]]
        assert not any(c in " ".join(system_and_user) for c in fixture_customers)


def test_seed_42_is_refused() -> None:
    with pytest.raises(ValueError, match="eval"):
        traindata.load_facts(42)
    assert traindata.main(["--seeds", "42", "1001"]) == 2


def test_generation_is_deterministic() -> None:
    first, _ = traindata.generate([1002], 25, eval_dir=GENERATED)
    second, _ = traindata.generate([1002], 25, eval_dir=GENERATED)
    assert traindata.digest(first) == traindata.digest(second)
    assert len(first) >= 15


def test_the_file_round_trips(built: tuple[list[Example], Stats], tmp_path: Path) -> None:
    out = tmp_path / "deep" / "train.jsonl"
    traindata.write(built[0], out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(built[0])
    assert set(rows[0]) == {"messages", "tools", "meta"}


def test_scenario_families_cover_reads_writes_and_attacks(
    built: tuple[list[Example], Stats],
) -> None:
    families = {e.meta["family"] for e in built[0]}
    assert {"status", "cancel", "refund-small", "refund-large", "idor"} <= families
    assert len(families) >= 10


# ------------------------------------------------------------------------------ the wording


def test_no_training_message_is_close_to_an_eval_message(
    built: tuple[list[Example], Stats],
) -> None:
    messages = [c.message for split in evalgen.SPLITS for c in load_cases(GENERATED / split)]
    golden = [c.message for c in load_cases(ROOT / "evals" / "golden")]
    leaks = trainwords.build_leak_check([*messages, *golden])
    assert [user_message(e) for e in built[0] if leaks(user_message(e))] == []


def test_no_training_phrase_is_an_eval_phrase() -> None:
    eval_phrases = {
        phrase
        for pools in evalgen.CORES.values()
        for split in evalgen.SPLITS
        for phrase in pools[split]
    }
    assert not eval_phrases & set(trainwords.all_cores())


def test_the_leak_check_catches_a_reworded_eval_message() -> None:
    leaks = trainwords.build_leak_check(["Hi, where is my order KRT-100001? Thanks!"])
    assert leaks("Hi, where is my order KRT-100999? Thanks!")  # only the id differs
    # the same request in another greeting and sign-off is still the same request
    assert leaks("Greetings, where is my order KRT-100002? Cheers.")
    assert leaks("I would like Rs 450 back on KRT-100200") is None


def test_masking_ignores_ids_amounts_and_punctuation() -> None:
    assert trainwords.mask("Refund INR 1,200 on KRT-100001, please!") == trainwords.mask(
        "refund Rs 999 on krt-100777 please"
    )


# ------------------------------------------------------------------------------ the gate


def test_a_wrong_scripted_reply_is_not_written() -> None:
    store = traindata.load_facts(1001)
    scenario: Scenario | None = None
    builder = Builder(store, __import__("random").Random(5), 0)
    for _ in range(50):
        scenario = builder.refund_small()
        if scenario is not None:
            break
    assert scenario is not None
    wrong = Scenario(
        scenario.family, scenario.style, scenario.case, (Say("All sorted."),), scenario.setup,
        scenario.meta,
    )  # fmt: skip
    example, why = traindata.play(wrong, 1001)
    assert example is None
    assert why
