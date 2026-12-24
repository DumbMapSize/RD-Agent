import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rdagent.components.coder.model_coder import evaluators
from rdagent.components.coder.model_coder import eva_utils
from rdagent.components.coder.model_coder.evaluators import ModelCoSTEEREvaluator
from rdagent.components.coder.model_coder.eva_utils import ModelFinalEvaluator, _parse_final_decision
from rdagent.components.coder.model_coder.model import ModelFBWorkspace, ModelTask
from rdagent.scenarios.qlib.experiment.quant_experiment import QlibQuantScenario


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        ("true", True),
        ("TRUE", True),
        (" false ", False),
        ("False", False),
    ],
)
def test_parse_final_decision(value: object, expected: bool) -> None:
    assert _parse_final_decision(value) is expected


@pytest.mark.parametrize("value", [None, 0, 1, [], {}, "yes", "", "not false"])
def test_parse_final_decision_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match="Invalid final_decision"):
        _parse_final_decision(value)


def test_model_final_evaluator_treats_false_string_as_false(monkeypatch) -> None:
    backend = Mock()
    backend.chat_token_limit = 1000
    backend.build_messages_and_calculate_token.return_value = 1
    backend.build_messages_and_create_chat_completion.return_value = json.dumps(
        {"final_feedback": "implementation is invalid", "final_decision": "false"}
    )
    monkeypatch.setattr(eva_utils, "APIBackend", lambda: backend)
    monkeypatch.setattr(eva_utils, "T", lambda _uri: SimpleNamespace(r=lambda **_kwargs: "prompt"))

    task = ModelTask(
        name="test_model",
        description="test model",
        architecture="test architecture",
        hyperparameters={},
        training_hyperparameters={},
        model_type="Tabular",
    )
    workspace = ModelFBWorkspace(target_task=task)

    feedback, decision = ModelFinalEvaluator(scen=None).evaluate(
        target_task=task,
        implementation=workspace,
        gt_implementation=None,
        model_execution_feedback="success",
        model_shape_feedback="shape ok",
        model_value_feedback="value unavailable",
        model_code_feedback="code does not match task",
    )

    assert feedback == "implementation is invalid"
    assert decision is False


def test_model_costeer_evaluator_uses_declared_time_series_lookback(monkeypatch) -> None:
    task = ModelTask(
        name="test_time_series_model",
        description="test model",
        architecture="fixed 20-step model",
        hyperparameters={},
        training_hyperparameters={"time_series_lookback": 20},
        model_type="TimeSeries",
    )
    workspace = ModelFBWorkspace(target_task=task)
    execute = Mock(return_value=("execution succeeded", np.zeros((8, 1))))
    monkeypatch.setattr(workspace, "execute", execute)
    monkeypatch.setattr(evaluators, "shape_evaluator", lambda *_args: ("shape ok", True))
    monkeypatch.setattr(evaluators, "value_evaluator", lambda *_args: ("value ok", True))
    monkeypatch.setattr(evaluators.ModelCodeEvaluator, "evaluate", lambda *_args, **_kwargs: ("code ok", True))
    monkeypatch.setattr(
        evaluators.ModelFinalEvaluator,
        "evaluate",
        lambda *_args, **_kwargs: ("implementation accepted", True),
    )

    feedback = ModelCoSTEEREvaluator(scen=SimpleNamespace(model_output_channel=1)).evaluate(
        target_task=task,
        implementation=workspace,
        gt_implementation=None,
    )

    assert execute.call_args.kwargs["num_timesteps"] == 20
    assert feedback.final_decision is True


@pytest.fixture
def model_review(monkeypatch):
    backend = Mock(chat_token_limit=100000)
    backend.build_messages_and_calculate_token.return_value = 100
    monkeypatch.setattr(eva_utils, "APIBackend", lambda: backend)
    task = ModelTask(
        name="score", description="predict a score", architecture="linear",
        hyperparameters={}, training_hyperparameters={}, model_type="Tabular",
    )
    workspace = ModelFBWorkspace(target_task=task)
    workspace.file_dict["model.py"] = "model_cls = Score"
    monkeypatch.setattr(workspace, "execute", Mock(return_value=("ok", np.zeros((8, 1)))))
    scen = object.__new__(QlibQuantScenario)
    return ModelCoSTEEREvaluator(scen=scen), task, workspace, backend.build_messages_and_create_chat_completion


@pytest.mark.parametrize("model_type", ["Tabular", "TimeSeries"])
def test_quant_single_review_and_exact_reuse(model_review, model_type):
    agent, task, workspace, completion = model_review
    task.model_type = model_type
    if model_type == "TimeSeries":
        task.training_hyperparameters["time_series_lookback"] = 20
    completion.return_value = json.dumps(
        {"final_decision": True, "code_feedback": "OK", "final_feedback": "Matches task."}
    )
    result = agent.evaluate(task, workspace, None)
    assert result.final_decision is True and not result.final_decision_based_on_gt
    assert (result.code_feedback, result.final_feedback) == ("OK", "Matches task.")
    assert workspace.execute.call_args.kwargs["num_timesteps"] == (20 if model_type == "TimeSeries" else 40)
    request = completion.call_args.kwargs
    assert agent.scen.interface("model") in request["system_prompt"]
    for evidence in (task.get_task_information(), workspace.all_codes, result.shape_feedback, result.value_feedback):
        assert evidence.strip() in request["user_prompt"]

    kb = SimpleNamespace(success_task_to_knowledge_dict={task.get_task_information(): SimpleNamespace(feedback=result)})
    assert agent.evaluate(task, workspace, None, queried_knowledge=kb) is result
    workspace.execute.assert_called_once()
    completion.assert_called_once()


@pytest.mark.parametrize("output,approved", [(None, True), (None, False), (np.zeros((8, 2)), False)])
def test_quant_failed_review(model_review, output, approved):
    agent, task, workspace, completion = model_review
    workspace.execute.return_value = ("no output" if output is None else "ok", output)
    completion.return_value = json.dumps(
        {"final_decision": approved, "code_feedback": "Review", "final_feedback": "Diagnosis"}
    )
    result = agent.evaluate(task, workspace, None)
    assert result.final_decision is False
    assert result.final_feedback == ("no output" if approved else "Diagnosis")
    assert result.shape_feedback in completion.call_args.kwargs["user_prompt"]
    completion.assert_called_once()


def test_quant_malformed_review_is_not_a_verdict(model_review):
    agent, task, workspace, completion = model_review
    completion.return_value = json.dumps(
        {"final_decision": "false", "code_feedback": "OK", "final_feedback": "Invalid"}
    )
    with pytest.raises(ValueError, match="final_decision"):
        agent.evaluate(task, workspace, None)


@pytest.mark.parametrize("ground_truth", [False, True])
def test_other_scenarios_and_ground_truth_keep_two_reviews(model_review, ground_truth):
    agent, task, workspace, completion = model_review
    if not ground_truth:
        agent = ModelCoSTEEREvaluator(scen=None)
    completion.side_effect = ["OK", json.dumps({"final_decision": True, "final_feedback": "Matches."})]
    result = agent.evaluate(task, workspace, workspace if ground_truth else None)
    assert result.final_decision is True and result.final_decision_based_on_gt is ground_truth
    assert completion.call_count == 2
