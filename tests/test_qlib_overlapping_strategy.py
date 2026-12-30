from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qlib.backtest.decision import Order, OrderDir
from qlib.backtest.position import Position
from qlib.backtest.utils import CommonInfrastructure, LevelInfrastructure

from rdagent.scenarios.qlib.experiment import delisting
from rdagent.scenarios.qlib.experiment.overlapping_strategy import OverlappingTopkStrategy


class _FakeCalendar:
    def __init__(self, dates: list[pd.Timestamp]):
        self.dates = dates
        self.step = 0

    def get_trade_step(self):
        return self.step

    def get_step_time(self, trade_step=None, shift=0):
        idx = (self.step if trade_step is None else trade_step) - shift
        day = self.dates[idx]
        return day, day


class _FakeExchange:
    def __init__(self, prices: dict[str, float], *, blocked_buy=(), blocked_sell=(), open_cost=0.0005, close_cost=0.0010):
        self.prices = dict(prices)
        self.blocked_buy = set(blocked_buy)
        self.blocked_sell = set(blocked_sell)
        self.open_cost = open_cost
        self.close_cost = close_cost
        self.min_cost = 0.0

    def is_stock_tradable(self, stock_id, start_time=None, end_time=None, direction=None):
        if direction == OrderDir.BUY:
            return stock_id not in self.blocked_buy
        if direction == OrderDir.SELL:
            return stock_id not in self.blocked_sell
        return stock_id not in self.blocked_buy and stock_id not in self.blocked_sell

    def get_deal_price(self, stock_id, start_time=None, end_time=None, direction=None):
        return self.prices.get(stock_id)

    def get_factor(self, stock_id, start_time=None, end_time=None):
        return 1.0

    def round_amount_by_trade_unit(self, amount, factor):
        return float(int(amount // 100) * 100)

    def check_order(self, order):
        return order.amount > 0

    def deal_order(self, order, position: Position):
        price = self.prices[order.stock_id]
        trade_val = order.amount * price
        if order.direction == Order.SELL:
            cost = trade_val * self.close_cost
            position.position["cash"] += trade_val - cost
            remaining = position.position[order.stock_id]["amount"] - order.amount
            if remaining <= 0:
                del position.position[order.stock_id]
            else:
                position.position[order.stock_id]["amount"] = remaining
            return trade_val, cost, price
        cost = trade_val * self.open_cost
        position.position["cash"] -= trade_val + cost
        if order.stock_id in position.position:
            position.position[order.stock_id]["amount"] += order.amount
            position.position[order.stock_id]["price"] = price
        else:
            position.position[order.stock_id] = {"amount": order.amount, "price": price, "count_day": 1}
        return trade_val, cost, price


def _run_step(strategy: OverlappingTopkStrategy, cal: _FakeCalendar, ex: _FakeExchange, pos: Position, step: int):
    cal.step = step
    decision = strategy.generate_trade_decision()
    orders = decision.get_decision()
    for order in orders:
        ex.deal_order(order, pos)
    return orders


def _make_strategy(
    monkeypatch, signal_df: pd.DataFrame, dates: list[pd.Timestamp], ex: _FakeExchange, pos: Position, *, topk=2, hold_days=2, retired=()
):
    monkeypatch.setattr(delisting, "load_delisting_intervals", lambda: list(retired))
    cal = _FakeCalendar(dates)
    strat = OverlappingTopkStrategy(
        signal=signal_df,
        topk=topk,
        hold_days=hold_days,
        risk_degree=1.0,
        forbid_all_trade_at_limit=False,
        level_infra=LevelInfrastructure(trade_calendar=cal),
        common_infra=CommonInfrastructure(trade_account=SimpleNamespace(current_position=pos), trade_exchange=ex),
    )
    strat.reset()
    return strat, cal


def test_overlapping_weights_net_out_unchanged_holdings_with_zero_orders(monkeypatch):
    dates = list(pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]))
    rows = []
    # Same Top-2 (A, B) on day 0 and day 1; rotates to (B, C) on day 2
    daily = [
        {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
        {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
        {"B": 4.0, "C": 3.0, "A": 2.0, "D": 1.0},
        {"B": 4.0, "C": 3.0, "A": 2.0, "D": 1.0},
    ]
    for d, scores in zip(dates, daily, strict=True):
        for code, val in scores.items():
            rows.append((d, code, val))
    sig = pd.DataFrame(rows, columns=["datetime", "instrument", "score"]).set_index(["datetime", "instrument"])
    ex = _FakeExchange({"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0}, open_cost=0.0, close_cost=0.0)
    pos = Position(cash=100_000.0)
    strat, cal = _make_strategy(monkeypatch, sig, dates, ex, pos, topk=2, hold_days=2)

    # Step 1 (pred=day 0): initial 50% A, 50% B
    orders1 = _run_step(strat, cal, ex, pos, step=1)
    assert {(o.stock_id, o.direction, o.amount) for o in orders1} == {
        ("A", Order.BUY, 5000.0),
        ("B", Order.BUY, 5000.0),
    }

    # Step 2 (pred=day 1): unchanged Top-2 -> exact zero orders / zero turnover
    orders2 = _run_step(strat, cal, ex, pos, step=2)
    assert orders2 == []

    # Step 3 (pred=day 2): tranches = [[A, B], [B, C]] -> target 25% A, 50% B, 25% C
    orders3 = _run_step(strat, cal, ex, pos, step=3)
    assert {(o.stock_id, o.direction, o.amount) for o in orders3} == {
        ("A", Order.SELL, 2500.0),
        ("C", Order.BUY, 2500.0),
    }
    assert pos.get_stock_amount("A") == pytest.approx(2500.0)
    assert pos.get_stock_amount("B") == pytest.approx(5000.0)
    assert pos.get_stock_amount("C") == pytest.approx(2500.0)


def test_overlapping_respects_directional_limits_and_delisting_settlement(monkeypatch):
    dates = list(pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    rows = [
        (dates[0], "A", 4.0), (dates[0], "B", 3.0), (dates[0], "C", 2.0), (dates[0], "D", np.nan),
        (dates[1], "A", 1.0), (dates[1], "B", 4.0), (dates[1], "C", 3.0), (dates[1], "D", np.inf),
        (dates[2], "A", 1.0), (dates[2], "B", 4.0), (dates[2], "C", 3.0), (dates[2], "D", 0.0),
    ]
    sig = pd.DataFrame(rows, columns=["datetime", "instrument", "score"]).set_index(["datetime", "instrument"])
    # On step 2: A is formally delisted; C is limit-up (cannot buy, can sell); B is limit-up (held, not selling)
    ex = _FakeExchange({"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0}, blocked_buy={"C"}, open_cost=0.0, close_cost=0.0)
    retired = [("A", date(2026, 1, 7), date.max)]
    pos = Position(cash=100_000.0)
    strat, cal = _make_strategy(monkeypatch, sig, dates, ex, pos, topk=2, hold_days=2, retired=retired)

    # Step 1 (2026-01-06): buys A and B (D is NaN so ignored)
    _run_step(strat, cal, ex, pos, step=1)
    assert set(pos.get_stock_list()) == {"A", "B"}

    # Step 2 (2026-01-07): A delists -> cash settled cleanly, excluded from tranche weights, C blocked from BUY
    orders2 = _run_step(strat, cal, ex, pos, step=2)
    assert "A" not in pos.get_stock_list()
    assert pos.delisting_settlements and pos.delisting_settlements[0]["instrument"] == "A"
    assert all(o.stock_id != "C" for o in orders2)
    assert all(o.stock_id != "A" for o in orders2)
    # B remains held and absorbs target weight without buying blocked C or non-finite D
    assert pos.get_stock_amount("B") > 5000.0


def test_overlapping_validates_params_and_resets_tranches(monkeypatch):
    with pytest.raises(ValueError, match="topk"):
        OverlappingTopkStrategy(signal=pd.DataFrame(), topk=0, hold_days=5)
    with pytest.raises(ValueError, match="hold_days"):
        OverlappingTopkStrategy(signal=pd.DataFrame(), topk=20, hold_days=0)

    dates = list(pd.to_datetime(["2026-01-05", "2026-01-06"]))
    sig = pd.DataFrame(
        [(dates[0], "A", 2.0), (dates[0], "B", 1.0)], columns=["datetime", "instrument", "score"]
    ).set_index(["datetime", "instrument"])
    ex = _FakeExchange({"A": 10.0, "B": 10.0})
    pos = Position(cash=10_000.0)
    strat, cal = _make_strategy(monkeypatch, sig, dates, ex, pos, topk=1, hold_days=5)
    _run_step(strat, cal, ex, pos, step=1)
    assert len(strat._tranches) == 1
    strat.reset()
    assert len(strat._tranches) == 0
