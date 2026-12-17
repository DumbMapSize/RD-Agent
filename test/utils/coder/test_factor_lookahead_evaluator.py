from unittest.mock import patch

import pytest

from rdagent.components.coder.factor_coder import eva_utils
from rdagent.components.coder.factor_coder.factor import FactorTask


def _evaluate() -> eva_utils.FactorLookaheadAuditResult:
    return eva_utils.FactorLookaheadEvaluator().evaluate(
        target_task=FactorTask("close", "Closing price", "close"),
        code="factor = df['close']",
        execution_feedback="ok",
        value_feedback="ok",
        gen_df=None,
    )


def test_lookahead_propagates_backend_failure() -> None:
    error = RuntimeError("Backend retries exhausted")
    with patch.object(eva_utils, "APIBackend") as backend:
        backend.return_value.build_messages_and_create_chat_completion.side_effect = error
        with pytest.raises(RuntimeError) as exc_info:
            _evaluate()
    assert exc_info.value is error


def test_lookahead_returns_uncertain_for_malformed_json() -> None:
    with patch.object(eva_utils, "APIBackend") as backend:
        backend.return_value.build_messages_and_create_chat_completion.return_value = "{"
        result = _evaluate()

    assert result.decision == "uncertain"
    assert "Failed to parse lookahead audit response" in result.evidence
    assert result.raw_response == "{"
