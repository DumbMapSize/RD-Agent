"""Low-variance overlapping Top-K daily strategy with A-share execution rules."""

from __future__ import annotations

import copy
import math
from collections import deque

import pandas as pd
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy

from rdagent.scenarios.qlib.experiment.delisting import DelistingSettlementMixin, _FiniteSignal


class _BaseOverlappingTopkStrategy(BaseSignalStrategy):
    """Core stateless overlapping H-day Top-K strategy before delisting settlement mixin."""

    def __init__(
        self,
        *,
        topk: int,
        hold_days: int = 5,
        forbid_all_trade_at_limit: bool = False,
        risk_degree: float = 0.95,
        **kwargs,
    ):
        if type(topk) is not int or topk <= 0:
            raise ValueError(f"topk must be a positive integer, got {topk!r}")
        if type(hold_days) is not int or hold_days <= 0:
            raise ValueError(f"hold_days must be a positive integer, got {hold_days!r}")
        super().__init__(risk_degree=risk_degree, **kwargs)
        self.topk = topk
        self.hold_days = hold_days
        self.forbid_all_trade_at_limit = bool(forbid_all_trade_at_limit)
        self._tranches: deque[list[str]] = deque(maxlen=self.hold_days)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._tranches = deque(maxlen=self.hold_days)

    def _target_weights(self, inactive: set[str] | frozenset[str] = frozenset()) -> dict[str, float]:
        if not self._tranches:
            return {}
        active_tranches = [
            [code for code in tranche if code not in inactive]
            for tranche in self._tranches
        ]
        active_tranches = [tranche for tranche in active_tranches if tranche]
        if not active_tranches:
            return {}
        weights: dict[str, float] = {}
        inv_n = 1.0 / len(active_tranches)
        for tranche in active_tranches:
            per_stock = inv_n / len(tranche)
            for code in tranche:
                weights[code] = weights.get(code, 0.0) + per_stock
        return weights

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)
        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if pred_score is None:
            return TradeDecisionWO([], self)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]

        ranked = pred_score.sort_values(ascending=False, kind="mergesort")
        daily_topk = list(ranked.index[: self.topk])
        if daily_topk:
            self._tranches.append(daily_topk)

        inactive = getattr(self.signal, "inactive", frozenset())
        target_weights = self._target_weights(inactive=inactive)
        if not target_weights:
            return TradeDecisionWO([], self)

        current_temp = copy.deepcopy(self.trade_position)
        total_value = float(current_temp.calculate_value())
        investable = total_value * float(self.get_risk_degree(trade_step))
        sell_dir = None if self.forbid_all_trade_at_limit else OrderDir.SELL
        buy_dir = None if self.forbid_all_trade_at_limit else OrderDir.BUY

        sell_order_list: list[Order] = []
        buy_order_list: list[Order] = []

        # Execute sells first on a scratch copy of the position to obtain exact post-sell cash.
        for code in sorted(current_temp.get_stock_list()):
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=sell_dir,
            ):
                continue
            cur_amount = float(current_temp.get_stock_amount(code=code))
            if cur_amount <= 0:
                continue
            target_w = target_weights.get(code, 0.0)
            if target_w <= 0.0:
                sell_amount = cur_amount
            else:
                deal_price = self.trade_exchange.get_deal_price(
                    stock_id=code,
                    start_time=trade_start_time,
                    end_time=trade_end_time,
                    direction=OrderDir.SELL,
                )
                if deal_price is None or not math.isfinite(deal_price) or deal_price <= 0:
                    continue
                target_amount = (investable * target_w) / float(deal_price)
                if cur_amount <= target_amount:
                    continue
                factor = self.trade_exchange.get_factor(
                    stock_id=code, start_time=trade_start_time, end_time=trade_end_time
                )
                sell_amount = float(
                    self.trade_exchange.round_amount_by_trade_unit(cur_amount - target_amount, factor)
                )
                sell_amount = min(sell_amount, cur_amount)
            if sell_amount <= 0:
                continue
            sell_order = Order(
                stock_id=code,
                amount=sell_amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(sell_order):
                sell_order_list.append(sell_order)
                self.trade_exchange.deal_order(sell_order, position=current_temp)

        # Compute tradable buy deficits and scale proportionally if cash is tighter than desired buys.
        buy_needs: list[tuple[str, float, float]] = []
        held_codes = set(current_temp.get_stock_list())
        for code in sorted(target_weights):
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=buy_dir,
            ):
                continue
            deal_price = self.trade_exchange.get_deal_price(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=OrderDir.BUY,
            )
            if deal_price is None or not math.isfinite(deal_price) or deal_price <= 0:
                continue
            cur_amount = float(current_temp.get_stock_amount(code=code)) if code in held_codes else 0.0
            need_val = investable * target_weights[code] - cur_amount * float(deal_price)
            if need_val > 0:
                buy_needs.append((code, need_val, float(deal_price)))

        total_need = sum(need for _, need, _ in buy_needs)
        avail_cash = max(0.0, float(current_temp.get_cash()))
        open_cost = float(getattr(self.trade_exchange, "open_cost", 0.0) or 0.0)
        min_cost = float(getattr(self.trade_exchange, "min_cost", 0.0) or 0.0)
        # Keep enough cash buffer for proportional open_cost and per-order min_cost.
        usable_cash = max(0.0, avail_cash - min_cost * len(buy_needs)) / (1.0 + open_cost)
        scale = min(1.0, usable_cash / total_need) if total_need > 0 else 0.0

        if scale > 0:
            for code, need_val, deal_price in buy_needs:
                factor = self.trade_exchange.get_factor(
                    stock_id=code, start_time=trade_start_time, end_time=trade_end_time
                )
                buy_amount = float(
                    self.trade_exchange.round_amount_by_trade_unit((need_val * scale) / deal_price, factor)
                )
                if buy_amount <= 0:
                    continue
                buy_order = Order(
                    stock_id=code,
                    amount=buy_amount,
                    start_time=trade_start_time,
                    end_time=trade_end_time,
                    direction=Order.BUY,
                )
                buy_order_list.append(buy_order)

        return TradeDecisionWO(sell_order_list + buy_order_list, self)


class OverlappingTopkStrategy(DelistingSettlementMixin, _BaseOverlappingTopkStrategy):
    """Equal-weight overlapping H-day Top-K strategy with directional limit checks and delisting settlement."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.signal = _FiniteSignal(self.signal)
