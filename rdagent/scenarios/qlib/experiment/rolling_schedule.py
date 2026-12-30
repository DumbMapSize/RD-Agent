"""Resolve rolling-fold schedules against a daily trading calendar."""

from datetime import date

import pandas as pd

SEGMENTS = ("train", "valid", "test")
_DATE_FIELDS = ("test_start", "test_end")
_INTEGER_FIELDS = ("step_trading_days", "window_years", "valid_months", "purge_trading_days", "label_horizon")
SCHEDULE_FIELDS = (*_DATE_FIELDS, *_INTEGER_FIELDS)
PROMPT_SETTINGS = ("qlib_factor_experiment_setting", "qlib_model_experiment_setting")
PRICE_LABEL_HORIZON = 10


def iso_day(value, field: str) -> str:
    if isinstance(value, (str, date)):
        text = str(value)
        try:
            if date.fromisoformat(text).isoformat() == text:
                return text
        except ValueError:
            pass
    raise ValueError(f"{field} must be a YYYY-MM-DD date")


def parse_rolling_schedule(schedule: dict) -> dict:
    if not isinstance(schedule, dict):
        raise ValueError("multi_fold.schedule must be a mapping")
    missing = set(SCHEDULE_FIELDS) - schedule.keys()
    extra = schedule.keys() - set(SCHEDULE_FIELDS)
    if missing or extra:
        raise ValueError(
            f"Invalid multi_fold.schedule fields: missing {sorted(missing)}, unknown {sorted(map(str, extra))}"
        )
    parsed = {key: iso_day(schedule[key], f"multi_fold.schedule.{key}") for key in _DATE_FIELDS}
    if parsed["test_start"] > parsed["test_end"]:
        raise ValueError("multi_fold.schedule.test_start must be on or before test_end")
    for key in _INTEGER_FIELDS:
        value = schedule[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"multi_fold.schedule.{key} must be a positive integer")
        parsed[key] = value
    if parsed["purge_trading_days"] < parsed["label_horizon"]:
        raise ValueError("multi_fold.schedule.purge_trading_days must be at least label_horizon")
    return parsed


def daily_calendar(calendar) -> pd.DatetimeIndex:
    try:
        sessions = pd.DatetimeIndex(calendar)
    except (TypeError, ValueError) as exc:
        raise ValueError("Trading calendar must contain daily dates") from exc
    if (
        sessions.empty
        or sessions.hasnans
        or sessions.tz is not None
        or not sessions.equals(sessions.normalize())
        or not sessions.is_unique
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("Trading calendar must contain non-empty, unique, increasing daily dates")
    return sessions


def resolve_rolling_folds(schedule: dict, calendar) -> list[dict]:
    """Return the same concrete fold records as an explicit multi_fold.folds list."""
    spec = parse_rolling_schedule(schedule)
    sessions = daily_calendar(calendar)
    test_start, test_end = (pd.Timestamp(spec[key]) for key in _DATE_FIELDS)
    if test_start < sessions[0] or test_end > sessions[-1]:
        raise ValueError("Trading calendar does not cover the requested test window")
    start = int(sessions.searchsorted(test_start))
    stop = int(sessions.searchsorted(test_end, side="right"))
    if start >= stop:
        raise ValueError("Requested test window contains no trading sessions")

    folds = []
    step = spec["step_trading_days"]
    for number, pos in enumerate(range(start, stop, step), 1):
        name = f"F{number:02d}_{sessions[pos]:%Y%m}"
        valid_end_pos = pos - spec["label_horizon"]
        if valid_end_pos < 0:
            raise ValueError(f"Fold {name} has insufficient calendar history for label_horizon")
        valid_end = sessions[valid_end_pos]
        try:
            train_target = valid_end - pd.DateOffset(years=spec["window_years"])
            valid_target = valid_end - pd.DateOffset(months=spec["valid_months"])
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Fold {name} has an out-of-range rolling lookback") from exc
        if min(train_target, valid_target) < sessions[0]:
            raise ValueError(f"Fold {name} has insufficient calendar history for the full rolling window")
        train_start = int(sessions.searchsorted(train_target))
        valid_start = int(sessions.searchsorted(valid_target))
        train_end = valid_start - spec["purge_trading_days"] - 1
        if train_end < 0:
            raise ValueError(f"Fold {name} has insufficient calendar history for the purge")
        if train_start > train_end:
            raise ValueError(f"Fold {name} has an empty train segment after applying the purge")
        bounds = ((train_start, train_end), (valid_start, valid_end_pos), (pos, min(pos + step, stop) - 1))
        folds.append({
            # The ordinal distinguishes folds that start in the same month.
            "name": name,
            **{segment: [sessions[a].date().isoformat(), sessions[b].date().isoformat()]
               for segment, (a, b) in zip(SEGMENTS, bounds, strict=True)},
        })
    return folds


def rolling_date_bounds(folds: list[dict], label_horizon: int, calendar) -> dict:
    sessions = daily_calendar(calendar)
    first, last = sessions.get_indexer([folds[0]["test"][0], folds[-1]["test"][1]])
    if first < 0 or last < 0 or last + label_horizon >= len(sessions):
        raise ValueError("Trading calendar must cover the test signals and their label maturity sessions")
    return {
        "first_train": min(fold["train"][0] for fold in folds),
        "label_maturity_end": sessions[last + label_horizon].date().isoformat(),
        "backtest": {
            "start_time": sessions[first + 1].date().isoformat(),
            "end_time": sessions[last + 1].date().isoformat(),
        },
    }


def _date_range(config: dict, field: str) -> dict:
    return {key: iso_day(config.get(key), f"{field}.{key}") for key in ("start_time", "end_time")}


def validate_rolling_dates(config: dict, bounds: dict) -> None:
    """Check the ranges used by replay and by the actual dataset and portfolio record."""
    task = config["task"]
    declared_handler = config.get("data_handler_config", {})
    dataset_handler = task["dataset"]["kwargs"]["handler"]["kwargs"]
    for field, handler in (
        ("data_handler_config", declared_handler),
        ("task.dataset handler", {**declared_handler, **dataset_handler}),
    ):
        dates = _date_range(handler, field)
        if dates["start_time"] > bounds["first_train"] or dates["end_time"] < bounds["label_maturity_end"]:
            raise ValueError(f"{field} must cover the rolling folds through {bounds['label_maturity_end']}")

    declared_backtest = config.get("port_analysis_config", {}).get("backtest", {})
    if _date_range(declared_backtest, "port_analysis_config.backtest") != bounds["backtest"]:
        raise ValueError(f"port_analysis_config.backtest must match stitched execution dates {bounds['backtest']}")
    records = task.get("record", [])
    for record in [records] if isinstance(records, dict) else records:
        record_backtest = record.get("kwargs", {}).get("config", {}).get("backtest")
        if record_backtest is not None and _date_range(record_backtest, "record backtest") != bounds["backtest"]:
            raise ValueError(f"Portfolio record backtest must match stitched execution dates {bounds['backtest']}")


def describe_rolling_window(schedule: dict, folds: list[dict], calendar) -> str:
    sessions = daily_calendar(calendar)
    start, end = folds[0]["test"][0], folds[-1]["test"][1]
    first, last = sessions.get_indexer(folds[-1]["test"])
    return (
        f"S5: {schedule['window_years']}-year rolling window with {schedule['valid_months']} months of validation, "
        f"a {schedule['purge_trading_days']}-session train/validation purge and a "
        f"{schedule['label_horizon']}-session label horizon for fold boundaries. "
        f"{len(folds)} contiguous test folds of up to {schedule['step_trading_days']} trading days "
        f"({last - first + 1} in the last fold), spanning {start}..{end}."
    )
