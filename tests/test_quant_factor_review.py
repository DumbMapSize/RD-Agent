import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from pydantic import ValidationError

from rdagent.components.coder.factor_coder import eva_utils
from rdagent.components.coder.factor_coder.config import FACTOR_COSTEER_SETTINGS
from rdagent.components.coder.factor_coder.evaluators import FactorEvaluatorForCoder
from rdagent.components.coder.factor_coder.factor import FactorTask
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorScenario
from rdagent.scenarios.qlib.experiment.quant_experiment import QlibQuantScenario


@pytest.fixture
def task():
    return FactorTask("mom", "One-day return", "close / lag(close, 1) - 1")


@pytest.fixture
def frame():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=3), ["SH600000"]], names=["datetime", "instrument"]
    )
    return pd.DataFrame({"mom": [float("nan"), 0.02, -0.01]}, index=index, dtype="float32")


def implementation(task, frame):
    return SimpleNamespace(
        target_task=task,
        execute=Mock(return_value=("ok" if frame is not None else "execution failed", frame)),
        all_codes="result = close.groupby('instrument').pct_change()",
    )


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(FACTOR_COSTEER_SETTINGS, "lookahead_audit_enabled", True)
    api = Mock(chat_token_limit=100000)
    api.build_messages_and_calculate_token.return_value = 500
    monkeypatch.setattr(eva_utils, "APIBackend", lambda **kwargs: api)
    return api.build_messages_and_create_chat_completion


def evaluator(scenario=QlibQuantScenario):
    scen = object.__new__(scenario)
    scen.get_scenario_all_desc = lambda *args, **kwargs: "Daily returns."
    return FactorEvaluatorForCoder(scen=scen)


PASS = json.dumps({"final_decision": True, "code_feedback": "OK", "final_feedback": "Correct."})
AUDIT = json.dumps({"lookahead_decision": "pass", "evidence": "Past observations only."})
FORMAT = json.dumps({"output_format_decision": True, "output_format_feedback": "Correct format."})


def test_normal_path_and_legacy_call_counts(task, frame, backend):
    impl = implementation(task, frame)
    backend.side_effect = [PASS, AUDIT, FORMAT, "OK", PASS, AUDIT]
    feedback = evaluator().evaluate(task, impl)
    assert feedback.final_decision and feedback.code_feedback == "OK"
    assert feedback.final_feedback == "Correct."
    assert backend.call_count == 2
    for call in backend.call_args_list:
        assert impl.all_codes in call.kwargs["user_prompt"]
        assert feedback.value_feedback in call.kwargs["user_prompt"]
    assert "2/3" in feedback.value_feedback and "33.33%" in feedback.value_feedback
    assert "2024-01-02" in feedback.value_feedback and "2024-01-04" in feedback.value_feedback
    assert "float32" in feedback.value_feedback
    backend.reset_mock()
    assert evaluator(QlibFactorScenario).evaluate(task, impl).final_decision
    assert backend.call_count == 4


def test_ground_truth_and_exact_reuse_keep_existing_paths(task, frame, backend):
    agent = evaluator()
    prices = frame.dropna()
    other = -prices.rename(index={"SH600000": "SZ000001"}, level="instrument")
    impl = implementation(task, pd.concat([prices, other]))
    backend.side_effect = [FORMAT, AUDIT]
    feedback = agent.evaluate(task, impl, gt_implementation=impl)
    assert feedback.final_decision and feedback.final_decision_based_on_gt
    assert "Correct format." in feedback.value_feedback
    kb = SimpleNamespace(success_task_to_knowledge_dict={task.get_task_information(): SimpleNamespace(feedback=feedback)})
    impl.execute.reset_mock()
    assert agent.evaluate(task, impl, queried_knowledge=kb) is feedback
    impl.execute.assert_not_called()
    assert backend.call_count == 2


@pytest.mark.parametrize("case", ["empty", "all_missing", "wrong_index", "wrong_name", "duplicate", "text", "extra"])
def test_format_evidence_reaches_reviewer(task, frame, backend, case):
    candidate, evidence = {
        "empty": (frame.iloc[:0], "0 rows"),
        "all_missing": (frame * float("nan"), "0/3"),
        "wrong_index": (frame.rename_axis(index={"instrument": "ticker"}), "ticker"),
        "wrong_name": (frame.rename(columns={"mom": "old"}), "old"),
        "duplicate": (pd.concat([frame, frame]), "Duplicate index"),
        "text": (frame.astype(str), "numeric"),
        "extra": (frame.assign(extra=1), "extra"),
    }[case]
    accept = case == "all_missing"
    backend.side_effect = [
        json.dumps({"final_decision": accept, "code_feedback": "Assessment", "final_feedback": "Reason"}),
        AUDIT,
    ]
    feedback = evaluator().evaluate(task, implementation(task, candidate))
    assert evidence in feedback.value_feedback
    assert feedback.value_feedback in backend.call_args_list[0].kwargs["user_prompt"]
    assert feedback.final_decision is accept
    assert backend.call_count == (2 if accept else 1)


@pytest.mark.parametrize("case", ["execution", "infinite", "date", "minute"])
@pytest.mark.parametrize("approved", [True, False])
def test_invalid_output_preserves_rejection_or_overrides_approval(task, frame, backend, case, approved):
    if case == "execution":
        frame = None
    elif case == "infinite":
        frame.iloc[1, 0] = float("inf")
    elif case == "date":
        frame = frame.rename_axis(index={"datetime": "date"})
    else:
        frame.index = frame.index.set_levels(pd.date_range("2024-01-02", periods=3, freq="min"), level=0)
    reason = f"Reviewer diagnosis: {case}"
    backend.return_value = PASS if approved else json.dumps(
        {"final_decision": False, "code_feedback": "Fix the implementation.", "final_feedback": reason}
    )
    feedback = evaluator().evaluate(task, implementation(task, frame))
    assert feedback.final_decision is False
    if approved:
        assert feedback.value_feedback in feedback.final_feedback
    else:
        assert feedback.final_feedback == reason
    assert backend.call_count == 1


def test_independent_audit_veto(task, frame, backend):
    backend.side_effect = [PASS, json.dumps({"lookahead_decision": "fail", "evidence": "Uses next close."})]
    feedback = evaluator().evaluate(task, implementation(task, frame))
    assert feedback.final_decision is False
    assert "Uses next close." in feedback.code_feedback
    assert backend.call_count == 2


@pytest.mark.parametrize("invalid", [{"final_decision": "false"}, {"final_feedback": " "}, {"code_feedback": None}])
def test_malformed_review_is_not_a_verdict(task, frame, backend, invalid):
    backend.return_value = json.dumps({**json.loads(PASS), **invalid})
    with pytest.raises(ValidationError):
        evaluator().evaluate(task, implementation(task, frame))
    assert backend.call_count == 1
