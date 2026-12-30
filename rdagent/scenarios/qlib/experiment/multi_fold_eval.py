"""Train fold-local models and evaluate their stitched out-of-sample signals."""

import argparse
import gc
import inspect
import json
import os
import random
import sys
from contextlib import ExitStack
from copy import deepcopy
from datetime import date
from functools import cache
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest
from qlib.config import C
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import DataLoader, QlibDataLoader, StaticDataLoader
from qlib.data.dataset.processor import DropnaLabel, Fillna, RobustZScoreNorm
from qlib.log import TimeInspector, get_module_logger
from qlib.model.trainer import _log_task_info
from qlib.utils import auto_filter_kwargs, get_callable_kwargs, init_instance_by_config
from qlib.utils.data import deepcopy_basic_type
from qlib.workflow import R
from qlib.workflow.cli import render_template, sys_config
from qlib.workflow.record_temp import PortAnaRecord, SignalRecord
from ruamel.yaml import YAML

from rdagent.scenarios.qlib.experiment import lightgbm_two_stage
from rdagent.scenarios.qlib.experiment.feature_processors import (
    DEFAULT_LIQUIDITY_EXPRESSION,
    CSRiskNeutralizeLabel,
    Float64Features,
    _load_risk_expressions,
)
from rdagent.scenarios.qlib.experiment.limit_expression_record import LimitExpressionPortAnaRecord
from rdagent.scenarios.qlib.experiment.rank_diagnostics import topk_label_diagnostic
from rdagent.scenarios.qlib.experiment.rolling_schedule import (
    SEGMENTS,
    parse_rolling_schedule,
    resolve_rolling_folds,
    rolling_date_bounds,
    validate_rolling_dates,
)

_INDEX_NAMES = ["datetime", "instrument"]
_PORTFOLIO_REPORT = "portfolio_analysis/report_normal_1day.pkl"


def _parse_multi_fold(spec: dict) -> tuple[list[dict] | dict, list[int]]:
    if not isinstance(spec, dict):
        raise ValueError("multi_fold must be a mapping")
    if ("folds" in spec) == ("schedule" in spec):
        raise ValueError("multi_fold must contain exactly one of folds or schedule")
    if spec.get("blend", "rank_avg") != "rank_avg":
        raise ValueError("multi_fold.blend must be rank_avg")
    seeds = spec.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("multi_fold.seeds must be a non-empty list of ints")
    if "schedule" in spec:
        return parse_rolling_schedule(spec["schedule"]), seeds
    supplied_folds = spec.get("folds")
    if not isinstance(supplied_folds, list) or not supplied_folds:
        raise ValueError("multi_fold.folds must be a non-empty list")

    folds, names = [], set()
    for entry in supplied_folds:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each fold must have a unique, non-empty name")
        fold = {"name": name}
        for segment in SEGMENTS:
            bounds = entry.get(segment)
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"Fold {name} {segment} must contain a start and end date")
            try:
                start, end = (date.fromisoformat(str(bound)).isoformat() for bound in bounds)
            except ValueError as exc:
                raise ValueError(f"Fold {name} {segment} must contain ISO dates") from exc
            if start > end:
                raise ValueError(f"Fold {name} {segment} start must be on or before its end")
            fold[segment] = [start, end]
        if not (fold["train"][1] < fold["valid"][0] and fold["valid"][1] < fold["test"][0]):
            raise ValueError(f"Fold {name} must have strictly ordered train, valid, and test segments")
        if folds and folds[-1]["test"][1] >= fold["test"][0]:
            raise ValueError("Fold test windows must be increasing and non-overlapping")
        folds.append(fold)
        names.add(name)
    return folds, seeds


def _parse_eval_topks(spec: dict) -> list[int] | None:
    topks = spec.get("eval_topks")
    if topks is not None and (
        not isinstance(topks, list)
        or not topks
        or any(type(k) is not int or k <= 0 for k in topks)
        or len(set(topks)) != len(topks)
    ):
        raise ValueError("multi_fold.eval_topks must be a non-empty list of distinct positive integers")
    return topks


def _parse_eval_hold_days(spec: dict) -> list[int] | None:
    hold_days = spec.get("eval_hold_days")
    if hold_days is not None and (
        not isinstance(hold_days, list)
        or not hold_days
        or any(type(h) is not int or h <= 0 for h in hold_days)
        or len(set(hold_days)) != len(hold_days)
    ):
        raise ValueError("multi_fold.eval_hold_days must be a non-empty list of distinct positive integers")
    return hold_days


def _parse_topk_dropout_reference(spec: dict) -> dict | None:
    ref = spec.get("topk_dropout_reference")
    if ref is None or ref is False:
        return None
    if ref is True:
        return {"topk": 20, "n_drop": 2}
    if not isinstance(ref, dict):
        raise ValueError("multi_fold.topk_dropout_reference must be a mapping or boolean")
    topk = ref.get("topk", 20)
    n_drop = ref.get("n_drop", 2)
    if type(topk) is not int or topk <= 0 or type(n_drop) is not int or n_drop <= 0:
        raise ValueError("multi_fold.topk_dropout_reference topk and n_drop must be positive integers")
    return {"topk": topk, "n_drop": n_drop}


def _parse_two_stage(spec: dict) -> lightgbm_two_stage.TwoStageConfig:
    options = spec.get("two_stage", {})
    if not isinstance(options, dict):
        raise ValueError("multi_fold.two_stage must be a mapping")
    try:
        return lightgbm_two_stage.TwoStageConfig(**options)
    except TypeError as exc:
        raise ValueError(f"Invalid multi_fold.two_stage options: {exc}") from exc


def _init_qlib(config: dict) -> None:
    init_config = deepcopy(config["qlib_init"])
    if "exp_manager" not in init_config:
        exp_manager = deepcopy(C["exp_manager"])
        exp_manager["kwargs"]["uri"] = os.environ.get("MLFLOW_TRACKING_URI") or (Path.cwd() / "mlruns").as_uri()
        init_config["exp_manager"] = exp_manager
    qlib.init(**init_config)


class _FoldDataLoader(DataLoader):
    def __init__(self, raw: pd.DataFrame) -> None:
        self.raw = raw

    def load(self, instruments=None, start_time=None, end_time=None) -> pd.DataFrame:
        return self.raw.copy(deep=False)


def _ordered_panel(frame: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    if set(frame.index.names) != set(_INDEX_NAMES) or not frame.index.is_unique:
        raise ValueError("Expected unique (datetime, instrument) rows")
    if list(frame.index.names) != _INDEX_NAMES:
        frame = frame.reorder_levels(_INDEX_NAMES)
    return frame if frame.index.is_monotonic_increasing else frame.sort_index()


def _uses_in_memory_risks(processor, columns):
    return all(("feature", name) in columns for name in processor.risk_features)


def _set_fold_liquidity(handler, columns, load_liquidity):
    # Only this built-in pipeline preserves the raw labeled rows before the
    # neutralizer. In-panel exposures still come from the processed fold.
    learn = handler.learn_processors
    if load_liquidity is None or handler.shared_processors or len(learn) != 2:
        return
    drop, risk = learn
    if (
        type(drop) is DropnaLabel and drop.fields_group == "label"
        and type(risk) is CSRiskNeutralizeLabel and risk.fields_group == "label"
        and risk.liquidity_expr == DEFAULT_LIQUIDITY_EXPRESSION and _uses_in_memory_risks(risk, columns)
        and all(
            type(proc) is Float64Features
            or (type(proc) in (RobustZScoreNorm, Fillna) and proc.fields_group == "feature")
            for proc in handler.infer_processors
        )
    ):
        risk._fold_liquidity = load_liquidity()


def _can_trim_fold_prefix(handler, columns, train_start):
    for proc in handler.get_all_processors():
        if type(proc) is CSRiskNeutralizeLabel:
            if not _uses_in_memory_risks(proc, columns):
                return False
            if proc.liquidity_expr is not None and not hasattr(proc, "_fold_liquidity"):
                return False
        elif type(proc) is RobustZScoreNorm:
            if proc.fit_start_time != train_start:
                return False
        elif type(proc) not in (DropnaLabel, Fillna, Float64Features):
            # A custom processor may use pre-train history in fit or transform.
            return False
    return True


def _fold_dataset(dataset_config: dict, raw: pd.DataFrame, fold: dict, *, load_liquidity=None):
    dataset_config = deepcopy(dataset_config)
    dataset_kwargs = dataset_config["kwargs"]
    handler_kwargs = dataset_kwargs["handler"]["kwargs"]
    dates = raw.index.get_level_values("datetime")
    stop = dates.searchsorted(pd.Timestamp(fold["test"][1]), side="right")
    loader = handler_kwargs["data_loader"] = _FoldDataLoader(raw)
    handler_kwargs["end_time"] = fold["test"][1]
    for group in ("shared_processors", "infer_processors", "learn_processors"):
        processors = handler_kwargs.get(group, [])
        for i, processor in enumerate(processors):
            if isinstance(processor, RobustZScoreNorm):
                processor.fit_start_time, processor.fit_end_time = fold["train"]
                continue
            if not isinstance(processor, (str, dict)):
                continue
            name = processor if isinstance(processor, str) else processor.get("class")
            if isinstance(name, str) and name.rsplit(".", 1)[-1] == "RobustZScoreNorm":
                if isinstance(processor, str):
                    processor = processors[i] = {"class": processor}
                processor.setdefault("kwargs", {}).update(
                    fit_start_time=fold["train"][0], fit_end_time=fold["train"][1]
                )
    init_data = handler_kwargs.pop("init_data", True)
    handler = DataHandlerLP(**handler_kwargs, init_data=False)
    dataset_type, _ = get_callable_kwargs(dataset_config, default_module="qlib.data.dataset")
    start = 0
    if dataset_type is DatasetH and not (dataset_kwargs.get("fetch_kwargs") or dataset_kwargs.get("handler_kwargs")):
        _set_fold_liquidity(handler, raw.columns, load_liquidity)
        if _can_trim_fold_prefix(handler, raw.columns, fold["train"][0]):
            start = dates.searchsorted(pd.Timestamp(fold["train"][0]))
    loader.raw = raw.iloc[start:stop]
    if init_data:
        with TimeInspector.logt("Init data"):
            handler.setup_data()
    dataset_kwargs["handler"] = handler
    dataset_kwargs["segments"] = {segment: fold[segment] for segment in SEGMENTS if segment in fold}
    return init_instance_by_config(dataset_config, default_module="qlib.data.dataset")


def _seeded_model(model_config: dict, seed: int):
    # Import torch before seeding so one-time import side effects cannot advance RNG state.
    try:
        import torch
    except ImportError:
        torch = None

    random.seed(seed)
    # NumPy requires a nonnegative 32-bit seed.
    numpy_seed = seed % (2**32)
    np.random.seed(numpy_seed)
    if torch is not None:
        torch_seed = seed % (2**64)
        torch.manual_seed(torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(torch_seed)

    model_type, kwargs = get_callable_kwargs(deepcopy(model_config))
    if model_type.__name__ == "LGBModel":
        kwargs.update(seed=seed, feature_fraction_seed=seed, bagging_seed=seed, data_random_seed=seed)
    elif "seed" in inspect.signature(model_type).parameters:
        kwargs["seed"] = numpy_seed
    return model_type(**kwargs)


def _single_column(values: pd.Series | pd.DataFrame, name: str) -> pd.Series:
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"Expected exactly one {name} column")
        values = values.iloc[:, 0]
    return values.rename(name)


def _blend_predictions(predictions: list[pd.Series]) -> pd.Series:
    if len(predictions) == 1:
        return predictions[0]
    scores = pd.concat(predictions, axis=1)
    ranks = scores.groupby(level="datetime").rank(method="average", pct=True)
    return ranks.mean(axis=1).rename("score")


def _rank_ic_metrics(rank_ic: pd.Series, prefix: str = "") -> dict:
    mean, std = rank_ic.mean(), rank_ic.std()
    return {
        f"{prefix}rank_ic": _finite_number(mean),
        f"{prefix}rank_icir": _finite_number(mean / std) if std > 0 else None,
    }


def _finite_number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _portfolio_metrics(report: pd.DataFrame) -> dict:
    net_excess = report["return"] - report["bench"] - report["cost"]
    # Reindexed folds have missing returns when the report omits an execution date.
    if not np.isfinite(net_excess.to_numpy(dtype=float, na_value=np.nan)).all():
        net_excess = net_excess.iloc[:0]
    with np.errstate(divide="ignore", invalid="ignore"):
        risk = risk_analysis(net_excess, freq="1day")["risk"]
    return {
        "ann_excess_return_with_cost": _finite_number(risk["annualized_return"]),
        "information_ratio_with_cost": _finite_number(risk["information_ratio"]),
        "max_drawdown_with_cost": _finite_number(risk["max_drawdown"]),
    }


def _fold_summary(per_fold: dict) -> dict:
    returns = {
        name: metrics["ann_excess_return_with_cost"]
        for name, metrics in per_fold.items()
        if metrics["ann_excess_return_with_cost"] is not None
    }
    worst = min(returns, key=returns.__getitem__) if returns else None
    resid_ics = [metrics["resid_rank_ic"] for metrics in per_fold.values()]
    return {
        "fold_count": len(per_fold),
        "positive_net_excess_folds": sum(value > 0 for value in returns.values()),
        "positive_resid_rank_ic_folds": sum(value is not None and value > 0 for value in resid_ics),
        "median_fold_ann_excess": _finite_number(median(returns.values())) if returns else None,
        "worst_fold_name": worst,
        "worst_fold_ann_excess": returns.get(worst),
    }


def _summary(
    folds: list[dict],
    seeds: list[int],
    scores: pd.Series,
    labels: pd.Series,
    residuals: pd.Series,
    report: pd.DataFrame,
) -> dict:
    _, rank_ic = calc_ic(scores, labels)
    _, resid_rank_ic = calc_ic(scores, residuals)
    signal_dates = pd.DatetimeIndex(scores.index.get_level_values("datetime").unique())
    calendar = pd.DatetimeIndex(D.calendar(freq="day"))
    positions = calendar.get_indexer(signal_dates)
    if ((positions < 0) | (positions + 1 >= len(calendar))).any():
        raise ValueError("QLib calendar must contain every signal date and its next session")
    execution_dates = pd.Series(calendar.take(positions + 1), index=signal_dates)
    if not isinstance(report.index, pd.DatetimeIndex) or not report.index.is_unique or report.index.hasnans:
        raise ValueError("Portfolio report must have unique execution dates")
    report = report.sort_index()

    def window_metrics(signals: pd.DatetimeIndex, trades: pd.Series) -> dict:
        return {
            "test_dates": len(signals),
            "report_dates": int(trades.isin(report.index).sum()),
            **_rank_ic_metrics(rank_ic.reindex(signals)),
            **_rank_ic_metrics(resid_rank_ic.reindex(signals), "resid_"),
            **_portfolio_metrics(report.reindex(trades)),
        }

    per_fold = {}
    for fold in folds:
        dates = execution_dates.loc[slice(*fold["test"])]
        per_fold[fold["name"]] = window_metrics(dates.index, dates)
    trade_years = execution_dates.dt.year
    annual = {
        str(year): window_metrics(signal_dates[signal_dates.year == year], execution_dates[trade_years == year])
        for year in sorted(set(signal_dates.year) | set(trade_years))
    }
    return {
        "folds": folds,
        "seeds": seeds,
        "overall": {
            **_rank_ic_metrics(rank_ic),
            **_rank_ic_metrics(resid_rank_ic, "resid_"),
            **_portfolio_metrics(report),
            "fold_summary": _fold_summary(per_fold),
        },
        "per_fold": per_fold,
        "annual": annual,
    }


def _mean_portfolio_metrics(entries: list[dict]) -> dict:
    if not entries:
        return {}
    return {
        key: _finite_number(np.mean([entry[key] for entry in entries]))
        if all(entry[key] is not None for entry in entries) else None
        for key in entries[0]
    }


def _portfolio_by_topk(record: PortAnaRecord, eval_topks: list[int], scores: pd.DataFrame, report: pd.DataFrame) -> dict:
    strategy = record.strategy_config
    primary = strategy["kwargs"]["topk"]
    metrics = {str(primary): _portfolio_metrics(report)}
    for k in eval_topks:
        if k != primary:
            alternate_strategy = deepcopy_basic_type(strategy)
            alternate_strategy["kwargs"].update(topk=k, signal=scores)
            portfolios, _ = backtest(
                strategy=alternate_strategy,
                executor=deepcopy_basic_type(record.executor_config),
                **deepcopy_basic_type(record.backtest_config),
            )
            metrics[str(k)] = _portfolio_metrics(portfolios["1day"][0])
    return metrics


def _overlapping_portfolio_grid(
    record: PortAnaRecord,
    eval_topks: list[int],
    eval_hold_days: list[int],
    scores: pd.DataFrame,
    report: pd.DataFrame,
) -> tuple[dict, dict]:
    strategy = record.strategy_config
    if strategy.get("class") != "OverlappingTopkStrategy":
        raise ValueError("multi_fold.eval_hold_days requires OverlappingTopkStrategy")
    primary_k = strategy["kwargs"]["topk"]
    primary_h = strategy["kwargs"].get("hold_days", 5)
    primary_metrics = _portfolio_metrics(report)
    grid: dict[str, dict] = {}
    by_primary_h: dict[str, dict] = {str(primary_k): primary_metrics}
    for k in eval_topks:
        for h in eval_hold_days:
            key = f"k{k}_h{h}"
            if k == primary_k and h == primary_h:
                cell = primary_metrics
            else:
                alternate_strategy = deepcopy_basic_type(strategy)
                alternate_strategy["kwargs"].update(topk=k, hold_days=h, signal=scores)
                portfolios, _ = backtest(
                    strategy=alternate_strategy,
                    executor=deepcopy_basic_type(record.executor_config),
                    **deepcopy_basic_type(record.backtest_config),
                )
                cell = _portfolio_metrics(portfolios["1day"][0])
            grid[key] = cell
            if h == primary_h:
                by_primary_h[str(k)] = cell
    return grid, by_primary_h


def _topk_dropout_reference(record: PortAnaRecord, ref_spec: dict, scores: pd.DataFrame) -> dict:
    strategy = record.strategy_config
    forbid = bool(strategy.get("kwargs", {}).get("forbid_all_trade_at_limit", False))
    ref_strategy = {
        "class": "HistoricalTopkDropoutStrategy",
        "module_path": "rdagent.scenarios.qlib.experiment.delisting",
        "kwargs": {
            "signal": scores,
            "topk": ref_spec["topk"],
            "n_drop": ref_spec["n_drop"],
            "forbid_all_trade_at_limit": forbid,
        },
    }
    portfolios, _ = backtest(
        strategy=ref_strategy,
        executor=deepcopy_basic_type(record.executor_config),
        **deepcopy_basic_type(record.backtest_config),
    )
    return _portfolio_metrics(portfolios["1day"][0])


def _dynamic_factor_names(loader, raw: pd.DataFrame) -> list:
    loaders = getattr(loader, "data_loader_l", (loader,))
    static_features = set()
    base_features = set()
    for child in loaders:
        if isinstance(child, StaticDataLoader):
            static_features.update(name for group, name in child.load().columns if group == "feature")
        elif isinstance(child, QlibDataLoader) and child.is_group and "feature" in child.fields:
            base_features.update(child.fields["feature"][1])
    if not static_features:
        return []
    static_features.difference_update(base_features)
    return [name for name in raw["feature"].columns if name in static_features]


def _factor_diagnostics(
    raw: pd.DataFrame, names: list, labels: pd.Series, residuals: pd.Series, importances: list[pd.DataFrame],
) -> dict:
    if importances:
        mean_importance = pd.concat(importances).groupby(level=0, sort=False).mean()
        # Break equal gain shares in training column order across all features.
        gain_ranks = mean_importance["gain"].rank(ascending=False, method="first")
    diagnostics = {}
    for name in names:
        factor = raw[("feature", name)].reindex(labels.index).to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(factor)
        values = pd.Series(np.where(finite, factor, np.nan), index=labels.index)
        _, resid_ic = calc_ic(values, residuals)
        top_excess = topk_label_diagnostic(values, labels, 20)["excess_label"]
        bot_excess = topk_label_diagnostic(-values, labels, 20)["excess_label"]
        has_importance = bool(importances) and name in mean_importance.index
        gain_rank = _finite_number(gain_ranks.loc[name]) if has_importance else None
        diagnostics[str(name)] = {
            "finite_fraction": float(finite.mean()),
            "nonzero_finite_fraction": float((finite & (factor != 0)).mean()),
            "standalone_resid_rank_ic": _finite_number(resid_ic.mean()),
            "standalone_top20_excess_bps": _finite_number(top_excess.mean() * 10_000),
            "standalone_bot20_excess_bps": _finite_number(bot_excess.mean() * 10_000),
            "lgbm_gain_share": _finite_number(mean_importance.loc[name, "gain"]) if has_importance else None,
            "lgbm_split_share": _finite_number(mean_importance.loc[name, "split"]) if has_importance else None,
            "lgbm_gain_rank": int(gain_rank) if gain_rank is not None else None,
        }
    return diagnostics


def evaluate(config_path: str):
    config = YAML(typ="safe", pure=True).load(render_template(config_path))
    sys_config(config, config_path)
    spec = config.get("multi_fold")
    fold_spec, seeds = _parse_multi_fold(spec)
    eval_topks = _parse_eval_topks(spec)
    eval_hold_days = _parse_eval_hold_days(spec)
    topk_dropout_ref = _parse_topk_dropout_reference(spec)
    two_stage = _parse_two_stage(spec)
    _init_qlib(config)
    if isinstance(fold_spec, dict):
        calendar = D.calendar(freq="day")
        folds = resolve_rolling_folds(fold_spec, calendar)
        bounds = rolling_date_bounds(folds, fold_spec["label_horizon"], calendar)
        validate_rolling_dates(config, bounds)
    else:
        folds = fold_spec
    logger = get_module_logger("multi_fold_eval")

    task = config["task"]
    dataset_config = task["dataset"]
    handler = dataset_config["kwargs"]["handler"]["kwargs"]
    data_range = {**config.get("data_handler_config", {}), **handler}
    loader = init_instance_by_config(handler["data_loader"], default_module="qlib.data.dataset.loader")
    raw = _ordered_panel(loader.load(data_range["instruments"], data_range["start_time"], data_range["end_time"]))
    factor_names = _dynamic_factor_names(loader, raw)
    del loader

    @cache
    def load_liquidity():
        # Start the expression at the same first labeled row as the original
        # full-prefix processor, then align it to each fold after DropnaLabel.
        labeled = raw["label"].dropna().index
        return _load_risk_expressions(labeled, [DEFAULT_LIQUIDITY_EXPRESSION])[DEFAULT_LIQUIDITY_EXPRESSION]

    liquidity_loader = load_liquidity if (
        C.provider == "LocalProvider" and C.dataset_provider == "LocalDatasetProvider"
        and C.expression_provider == "LocalExpressionProvider" and not C.get("custom_ops")
    ) else None
    reweighter = task.get("reweighter")
    with R.start(experiment_name=config.get("experiment_name", "workflow")), ExitStack() as portfolios:
        _log_task_info(task)
        recorder = R.get_recorder()
        fold_scores, fold_labels, fold_residuals = [], [], []
        rounds, fallback_count, importances = [], 0, []
        for fold in folds:
            dataset = _fold_dataset(dataset_config, raw, fold, load_liquidity=liquidity_loader)
            deployment = None
            calibration = None
            training_columns = None
            seed_scores = []
            for seed in seeds:
                model = _seeded_model(task["model"], seed)
                # Use QLib's logging stream to keep the marker ordered with training output.
                logger.info(f"Multi-fold run: fold={fold['name']}; seed={seed}")
                is_lgbm = type(model).__name__ == "LGBModel"
                prediction_dataset = dataset
                if two_stage.enabled and is_lgbm:
                    from qlib.contrib.model.gbdt import LGBModel

                    if (
                        type(model) is LGBModel and type(dataset) is DatasetH and not dataset.fetch_kwargs
                        and reweighter is None and len(seeds) > 1
                    ):
                        if calibration is None:
                            calibration = lightgbm_two_stage.prepare_calibration(model, dataset, two_stage)
                        budget, used_fallback = lightgbm_two_stage.calibrate(
                            model, dataset, two_stage, prepared=calibration
                        )
                    else:
                        budget, used_fallback = lightgbm_two_stage.calibrate(model, dataset, two_stage, reweighter)
                    rounds.append(budget)
                    fallback_count += used_fallback
                    if deployment is None:
                        deploy_fold = {"train": [fold["train"][0], fold["valid"][1]], "test": fold["test"]}
                        deployment = _fold_dataset(dataset_config, raw, deploy_fold, load_liquidity=liquidity_loader)
                    model = _seeded_model(lightgbm_two_stage.final_refit_config(task["model"], budget), seed)
                    fit_kwargs = {"reweighter": task["reweighter"]} if "reweighter" in task else {}
                    model.fit(deployment, num_boost_round=budget, early_stopping_rounds=0, **fit_kwargs)
                    prediction_dataset = deployment
                elif "reweighter" in task:
                    auto_filter_kwargs(model.fit)(dataset, reweighter=task["reweighter"])
                else:
                    model.fit(dataset)
                if is_lgbm and (two_stage.enabled or factor_names):
                    if training_columns is None:
                        if type(prediction_dataset) is DatasetH and not prediction_dataset.fetch_kwargs:
                            training_columns = pd.Index(prediction_dataset.handler.get_cols(col_set="feature"))
                        else:
                            training_columns = prediction_dataset.prepare("train", col_set="feature").columns
                    importances.append(lightgbm_two_stage.feature_importance(model, training_columns))
                # QLib models use the test segment by default. GeneralPTNN has no segment keyword.
                prediction = _ordered_panel(_single_column(model.predict(prediction_dataset), "score"))
                if np.isinf(prediction.to_numpy(dtype=float, na_value=np.nan)).any():
                    raise ValueError(f"Fold {fold['name']} seed {seed} produced infinite predictions")
                if not prediction.notna().any():
                    raise ValueError(f"Fold {fold['name']} seed {seed} produced no finite predictions")
                seed_scores.append(prediction)
            scores = _ordered_panel(_blend_predictions(seed_scores))
            labels = _single_column(SignalRecord.generate_label(dataset), "label")
            if scores.empty or not scores.index.isin(labels.index).all():
                raise ValueError(f"Fold {fold['name']} predictions must belong to its raw test sample")
            # Use the same fold-local evaluation labels for both LightGBM and GeneralPTNN.
            residuals = dataset.handler.fetch(slice(*fold["test"]), col_set="label", data_key=DataHandlerLP.DK_L)
            fold_scores.append(scores)
            fold_labels.append(labels.reindex(scores.index))
            fold_residuals.append(_single_column(residuals, "label").reindex(scores.index))
            del dataset, deployment, prediction_dataset, model, calibration
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        scores, labels, residuals = (
            _ordered_panel(pd.concat(parts)) for parts in (fold_scores, fold_labels, fold_residuals)
        )
        if not scores.index.equals(labels.index) or not scores.index.equals(residuals.index):
            raise ValueError("Stitched prediction and label indices differ")
        predictions = scores.to_frame()
        recorder.save_objects(**{"pred.pkl": predictions, "label.pkl": labels.to_frame()})

        records = task.get("record", [])
        portfolio_record = None
        for record in [records] if isinstance(records, dict) else records:
            record_type, kwargs = get_callable_kwargs(deepcopy(record), default_module="qlib.workflow.record_temp")
            if record_type is not SignalRecord:
                instance = record_type(recorder=recorder, **kwargs)
                if isinstance(instance, PortAnaRecord):
                    portfolios.close()
                    portfolio_record = instance
                    if type(instance) is LimitExpressionPortAnaRecord and isinstance(instance.strategy_config, dict):
                        strat_kwargs = instance.strategy_config.get("kwargs", {})
                        primary_k = strat_kwargs.get("topk")
                        primary_h = strat_kwargs.get("hold_days")
                        needs_extra = (
                            (eval_topks is not None and any(k != primary_k for k in eval_topks))
                            or (eval_hold_days is not None and any(h != primary_h for h in eval_hold_days))
                            or topk_dropout_ref is not None
                        )
                        if needs_extra:
                            portfolios.enter_context(instance.reuse_exchange())
                instance.generate()

        report = recorder.load_object(_PORTFOLIO_REPORT)
        summary = _summary(folds, seeds, scores, labels, residuals, report)
        if eval_hold_days is not None or eval_topks is not None or topk_dropout_ref is not None:
            if portfolio_record is None:
                raise ValueError("multi_fold portfolio diagnostics require a portfolio analysis record")
        if eval_hold_days is not None:
            grid_topks = eval_topks or [portfolio_record.strategy_config["kwargs"]["topk"]]
            grid, by_topk = _overlapping_portfolio_grid(portfolio_record, grid_topks, eval_hold_days, predictions, report)
            summary["overall"]["overlapping_portfolio"] = grid
            summary["overall"]["overlapping_mean"] = _mean_portfolio_metrics(list(grid.values()))
            if eval_topks is not None:
                summary["overall"]["portfolio_by_topk"] = by_topk
                if {"20", "30"} <= by_topk.keys():
                    summary["overall"]["k20_30_mean"] = _mean_portfolio_metrics([by_topk["20"], by_topk["30"]])
        elif eval_topks is not None:
            by_topk = _portfolio_by_topk(portfolio_record, eval_topks, predictions, report)
            summary["overall"]["portfolio_by_topk"] = by_topk
            if {"20", "30"} <= by_topk.keys():
                summary["overall"]["k20_30_mean"] = _mean_portfolio_metrics([by_topk["20"], by_topk["30"]])
        if topk_dropout_ref is not None:
            summary["overall"]["topk_dropout_reference"] = {
                **topk_dropout_ref,
                **_topk_dropout_reference(portfolio_record, topk_dropout_ref, predictions),
            }
        if rounds:
            summary["overall"]["lgbm_two_stage"] = {
                "median_num_boost_round": median(rounds),
                "min_num_boost_round": min(rounds),
                "max_num_boost_round": max(rounds),
                "fallback_count": fallback_count,
                "total_fits": len(rounds),
            }
        if factor_names:
            summary["factor_diagnostics"] = _factor_diagnostics(raw, factor_names, labels, residuals, importances)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "multi_fold_summary.json"
            path.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
            recorder.log_artifact(str(path))
        recorder.save_objects(config=config)
    return recorder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path")
    evaluate(parser.parse_args().config_path)
