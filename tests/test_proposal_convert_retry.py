from types import SimpleNamespace

import pytest

import rdagent.components.proposal as proposal_module
from rdagent.components.proposal import FactorHypothesis2Experiment


class _StubHypothesis2Experiment(FactorHypothesis2Experiment):
    convert_response_retry_sleep = 0.0

    def __init__(self) -> None:
        super().__init__()
        self.prepare_calls = 0
        self.convert_response_calls = 0

    def prepare_context(self, hypothesis, trace):
        self.prepare_calls += 1
        return {
            "experiment_output_format": "json",
            "target_hypothesis": "h",
            "target_list": [],
            "RAG": "",
        }, True

    def convert_response(self, response: str, hypothesis, trace):
        self.convert_response_calls += 1
        if response != "valid":
            raise KeyError("missing required field")
        return SimpleNamespace(converted=response)


def test_hypothesis2experiment_convert_does_not_retry_backend_failures(monkeypatch) -> None:
    backend_calls = 0

    class _FailingBackend:
        def build_messages_and_create_chat_completion(self, *args, **kwargs):
            nonlocal backend_calls
            backend_calls += 1
            raise RuntimeError("Failed to create chat completion after 10 retries.")

    monkeypatch.setattr(proposal_module, "APIBackend", _FailingBackend)
    converter = _StubHypothesis2Experiment()
    trace = SimpleNamespace(scen=SimpleNamespace(get_scenario_all_desc=lambda **kwargs: "desc"))

    with pytest.raises(RuntimeError, match="Failed to create chat completion after 10 retries."):
        converter.convert(SimpleNamespace(), trace)

    assert converter.prepare_calls == 1
    assert backend_calls == 1
    assert converter.convert_response_calls == 0


def test_hypothesis2experiment_convert_retries_only_convert_response_failures(monkeypatch) -> None:
    backend_outputs = iter(["bad_1", "bad_2", "valid"])
    backend_calls = 0

    class _RecoveringBackend:
        def build_messages_and_create_chat_completion(self, *args, **kwargs):
            nonlocal backend_calls
            backend_calls += 1
            return next(backend_outputs)

    monkeypatch.setattr(proposal_module, "APIBackend", _RecoveringBackend)
    converter = _StubHypothesis2Experiment()
    trace = SimpleNamespace(scen=SimpleNamespace(get_scenario_all_desc=lambda **kwargs: "desc"))

    result = converter.convert(SimpleNamespace(), trace)

    assert result.converted == "valid"
    assert converter.prepare_calls == 1
    assert backend_calls == 3
    assert converter.convert_response_calls == 3


def test_hypothesis2experiment_convert_stops_immediately_if_backend_fails_on_retry(monkeypatch) -> None:
    backend_calls = 0

    class _FailOnSecondCallBackend:
        def build_messages_and_create_chat_completion(self, *args, **kwargs):
            nonlocal backend_calls
            backend_calls += 1
            if backend_calls == 1:
                return "bad_schema"
            raise RuntimeError("Failed to create chat completion after 10 retries.")

    monkeypatch.setattr(proposal_module, "APIBackend", _FailOnSecondCallBackend)
    converter = _StubHypothesis2Experiment()
    trace = SimpleNamespace(scen=SimpleNamespace(get_scenario_all_desc=lambda **kwargs: "desc"))

    with pytest.raises(RuntimeError, match="Failed to create chat completion after 10 retries."):
        converter.convert(SimpleNamespace(), trace)

    assert converter.prepare_calls == 1
    assert backend_calls == 2
    assert converter.convert_response_calls == 1


def test_hypothesis2experiment_convert_exhausts_convert_response_retries(monkeypatch) -> None:
    backend_calls = 0

    class _BadSchemaBackend:
        def build_messages_and_create_chat_completion(self, *args, **kwargs):
            nonlocal backend_calls
            backend_calls += 1
            return "invalid"

    monkeypatch.setattr(proposal_module, "APIBackend", _BadSchemaBackend)
    converter = _StubHypothesis2Experiment()
    trace = SimpleNamespace(scen=SimpleNamespace(get_scenario_all_desc=lambda **kwargs: "desc"))

    with pytest.raises(KeyError, match="missing required field"):
        converter.convert(SimpleNamespace(), trace)

    assert converter.prepare_calls == 1
    assert backend_calls == converter.convert_response_retry_n + 1
    assert converter.convert_response_calls == converter.convert_response_retry_n + 1
