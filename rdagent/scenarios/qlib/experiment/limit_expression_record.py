from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any

from qlib.backtest import get_exchange
from qlib.backtest.high_performance_ds import NumpyQuote
from qlib.workflow.record_temp import PortAnaRecord


def normalize_limit_threshold(config: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert safe-YAML expression pairs to QLib's tuple-only API."""
    if config is None:
        return None
    normalized = copy.deepcopy(config)
    backtest = normalized.get("backtest")
    exchange_kwargs = backtest.get("exchange_kwargs") if isinstance(backtest, dict) else None
    if not isinstance(exchange_kwargs, dict):
        return normalized

    value = exchange_kwargs.get("limit_threshold")
    if not isinstance(value, (list, tuple)):
        return normalized
    if len(value) != 2 or not all(isinstance(item, str) and item for item in value):
        raise ValueError("limit_threshold must contain exactly two non-empty expressions")
    exchange_kwargs["limit_threshold"] = tuple(value)
    if any("OpeningLimit(" in item for item in value):
        from qlib.config import C
        from qlib.data.ops import Operators

        from rdagent.scenarios.qlib.experiment.limit_operators import OpeningLimit

        # QLib workers reconstruct their operator registry from this configuration.
        operator = {"class": "OpeningLimit", "module_path": OpeningLimit.__module__}
        custom_ops = C.get("custom_ops", [])
        if operator not in custom_ops:
            C.custom_ops = [*custom_ops, operator]
        if getattr(Operators, "OpeningLimit", None) is not OpeningLimit:
            Operators.register([OpeningLimit])
    return normalized


class LimitExpressionPortAnaRecord(PortAnaRecord):
    """Daily QLib record with opening limits and historical delisting settlement."""

    def __init__(self, recorder, config=None, **kwargs):
        super().__init__(recorder=recorder, config=normalize_limit_threshold(config), **kwargs)
        strategy = self.strategy_config
        if isinstance(strategy, dict) and (
            strategy.get("class"), strategy.get("module_path")
        ) == ("TopkDropoutStrategy", "qlib.contrib.strategy"):
            strategy.update({
                "class": "HistoricalTopkDropoutStrategy",
                "module_path": "rdagent.scenarios.qlib.experiment.delisting",
            })

    @contextmanager
    def reuse_exchange(self):
        """Share quotes for this record's daily TopK simulations."""
        config = self.backtest_config
        original_kwargs = config.get("exchange_kwargs")
        kwargs = {} if original_kwargs is None else original_kwargs
        strategy, executor = self.strategy_config, self.executor_config
        supported_strategies = {
            ("HistoricalTopkDropoutStrategy", "rdagent.scenarios.qlib.experiment.delisting"),
            ("OverlappingTopkStrategy", "rdagent.scenarios.qlib.experiment.overlapping_strategy"),
        }
        if (
            not isinstance(strategy, dict)
            or (strategy.get("class"), strategy.get("module_path")) not in supported_strategies
            or (executor.get("class"), executor.get("module_path"))
            != ("SimulatorExecutor", "qlib.backtest.executor")
            or executor["kwargs"].get("time_per_step") != "day"
            or "trade_exchange" in executor["kwargs"]
            or "trade_exchange" in strategy["kwargs"]
            or config.get("start_time") is None or config.get("end_time") is None
            or not isinstance(config.get("account", 1e9), (int, float))
            or ("exchange_kwargs" in config and original_kwargs is None)
            or kwargs.get("exchange") is not None or kwargs.get("extra_quote") is not None
            or kwargs.get("quote_cls", NumpyQuote) is not NumpyQuote
            or kwargs.get("freq", "day") != "day"
        ):
            yield
            return

        exchange_options = {"start_time": config["start_time"], "end_time": config["end_time"]} | kwargs
        template = None

        def exchange_for_run():
            nonlocal template
            if template is None:
                template = get_exchange(**exchange_options)
            # The daily simulator reads the quote table and keeps fills and positions
            # in the executor/account. Each exchange copy gets its own OrderHelper.
            return copy.copy(template)

        config["exchange_kwargs"] = {**kwargs, "exchange": {"func": exchange_for_run}}
        try:
            yield
        finally:
            if original_kwargs is None:
                config.pop("exchange_kwargs", None)
            else:
                config["exchange_kwargs"] = original_kwargs
