from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from qlib.backtest import get_exchange
from qlib.backtest import exchange
from ruamel.yaml import YAML
from qlib.workflow.cli import render_template

from rdagent.scenarios.qlib.experiment import limit_expression_record
from rdagent.scenarios.qlib.experiment.limit_expression_record import normalize_limit_threshold
from rdagent.scenarios.qlib.experiment.model_training import build_model_run_env


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = (
    "rdagent/scenarios/qlib/experiment/factor_template/conf_baseline.yaml",
    "rdagent/scenarios/qlib/experiment/factor_template/conf_combined_factors.yaml",
    "rdagent/scenarios/qlib/experiment/factor_template/conf_combined_factors_sota_model.yaml",
    "rdagent/scenarios/qlib/experiment/model_template/conf_baseline_factors_model.yaml",
    "rdagent/scenarios/qlib/experiment/model_template/conf_sota_factors_model.yaml",
)
EXPRESSIONS = (
    "OpeningLimit($limit_rate, 1)",
    "OpeningLimit($limit_rate, -1)",
)


def test_normalizer_converts_expression_list_without_mutating_source() -> None:
    source = {"backtest": {"exchange_kwargs": {"limit_threshold": list(EXPRESSIONS)}}}

    normalized = normalize_limit_threshold(source)

    assert normalized["backtest"]["exchange_kwargs"]["limit_threshold"] == EXPRESSIONS
    assert source["backtest"]["exchange_kwargs"]["limit_threshold"] == list(EXPRESSIONS)


def test_normalizer_keeps_legacy_float_compatible() -> None:
    source = {"backtest": {"exchange_kwargs": {"limit_threshold": 0.095}}}

    assert normalize_limit_threshold(source) == source


@pytest.mark.parametrize("value", [[], ["buy"], ["buy", ""], ["buy", "sell", "extra"]])
def test_normalizer_rejects_invalid_expression_lists(value: list[str]) -> None:
    source = {"backtest": {"exchange_kwargs": {"limit_threshold": value}}}

    with pytest.raises(ValueError, match="exactly two"):
        normalize_limit_threshold(source)


@pytest.mark.parametrize("relative_path", TEMPLATES)
def test_templates_use_uniform_per_instrument_limit_expression(monkeypatch, relative_path: str) -> None:
    for key, value in build_model_run_env({}, "Tabular", num_features=158).items():
        monkeypatch.setenv(key, value)
    yaml = YAML(typ="safe", pure=True)
    config = yaml.load(render_template(str(ROOT / relative_path)))
    port_config = config["port_analysis_config"]
    exchange_kwargs = port_config["backtest"]["exchange_kwargs"]
    record = next(item for item in config["task"]["record"] if item["class"] == "LimitExpressionPortAnaRecord")

    assert exchange_kwargs["limit_threshold"] == list(EXPRESSIONS)
    assert exchange_kwargs["deal_price"] == "open"
    assert exchange_kwargs["open_cost"] == 0.0005
    assert exchange_kwargs["close_cost"] == 0.0010
    assert exchange_kwargs["min_cost"] == 5
    assert port_config["strategy"]["class"] == "OverlappingTopkStrategy"
    assert port_config["strategy"]["module_path"] == "rdagent.scenarios.qlib.experiment.overlapping_strategy"
    assert port_config["strategy"]["kwargs"] == {
        "signal": "<PRED>", "topk": 20, "hold_days": 5, "forbid_all_trade_at_limit": False,
    }
    assert config["multi_fold"]["eval_topks"] == [20, 30]
    assert config["multi_fold"]["eval_hold_days"] == [5, 10]
    assert config["multi_fold"]["topk_dropout_reference"] == {"topk": 20, "n_drop": 2}
    assert record["module_path"] == "rdagent.scenarios.qlib.experiment.limit_expression_record"


@pytest.mark.parametrize("container", [list, tuple])
def test_normalizer_registers_opening_operator_for_workers(monkeypatch, container):
    from qlib.config import C
    from qlib.data.ops import Operators
    from rdagent.scenarios.qlib.experiment.limit_operators import OpeningLimit

    monkeypatch.setitem(C._config, "custom_ops", [])
    source = {"backtest": {"exchange_kwargs": {"limit_threshold": container(EXPRESSIONS)}}}
    normalize_limit_threshold(source)
    normalize_limit_threshold(source)
    assert Operators.OpeningLimit is OpeningLimit
    assert C.custom_ops == [{"class": "OpeningLimit", "module_path": OpeningLimit.__module__}]


@pytest.mark.parametrize(
    ("strategy_cls", "strategy_mod", "strategy_kwargs"),
    [
        ("TopkDropoutStrategy", "qlib.contrib.strategy", {"topk": 20, "n_drop": 2, "signal": "<PRED>"}),
        (
            "OverlappingTopkStrategy",
            "rdagent.scenarios.qlib.experiment.overlapping_strategy",
            {"topk": 20, "hold_days": 5, "signal": "<PRED>"},
        ),
    ],
)
def test_daily_topk_exchange_reuses_quotes_and_keeps_run_local_state(
    monkeypatch, strategy_cls: str, strategy_mod: str, strategy_kwargs: dict,
):
    dates = pd.date_range("2026-01-05", periods=2)
    index = pd.MultiIndex.from_product([["SH600000"], dates], names=["instrument", "datetime"])
    fetch = Mock(side_effect=lambda codes, fields, *args, **kwargs: pd.DataFrame(1.0, index=index, columns=fields))
    monkeypatch.setattr(exchange, "D", Mock(features=fetch))
    monkeypatch.setitem(exchange.C._config, "trade_unit", 100)
    record = limit_expression_record.LimitExpressionPortAnaRecord(Mock(), config={
        "strategy": {
            "class": strategy_cls, "module_path": strategy_mod,
            "kwargs": strategy_kwargs,
        },
        "backtest": {
            "start_time": "2026-01-05", "end_time": "2026-01-06",
            "exchange_kwargs": {"codes": ["SH600000"], "deal_price": "open", "limit_threshold": 0.095},
        },
    })
    original = record.backtest_config["exchange_kwargs"]
    with record.reuse_exchange():
        fetch.assert_not_called()
        first = get_exchange(**record.backtest_config["exchange_kwargs"])
        first_order_helper = first.get_order_helper()
        second = get_exchange(**record.backtest_config["exchange_kwargs"])
        assert first is not second and first.quote is second.quote
        assert second.get_order_helper() is not first_order_helper
        assert second.get_order_helper().exchange is second
    fetch.assert_called_once()
    assert record.backtest_config["exchange_kwargs"] is original

    record.executor_config["kwargs"]["time_per_step"] = "1min"
    with record.reuse_exchange():
        assert record.backtest_config["exchange_kwargs"] is original
