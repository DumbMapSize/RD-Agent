"""Train fold-local models and evaluate their stitched out-of-sample signals."""

import argparse
import gc
import inspect
import json
import os
import random
import sys
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import qlib
from qlib.config import C
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import DataLoader
from qlib.log import get_module_logger
from qlib.model.trainer import _log_task_info
from qlib.utils import auto_filter_kwargs, get_callable_kwargs, init_instance_by_config
from qlib.workflow import R
from qlib.workflow.cli import render_template, sys_config
from qlib.workflow.record_temp import SignalRecord
from ruamel.yaml import YAML

_SEGMENTS = ("train", "valid", "test")
_INDEX_NAMES = ["datetime", "instrument"]
_PORTFOLIO_REPORT = "portfolio_analysis/report_normal_1day.pkl"


def _parse_multi_fold(spec: dict) -> tuple[list[dict], list[int]]:
    if not isinstance(spec, dict):
        raise ValueError("multi_fold must be a mapping")
    if spec.get("blend", "rank_avg") != "rank_avg":
        raise ValueError("multi_fold.blend must be rank_avg")
    seeds = spec.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("multi_fold.seeds must be a non-empty list of ints")
    supplied_folds = spec.get("folds")
    if not isinstance(supplied_folds, list) or not supplied_folds:
        raise ValueError("multi_fold.folds must be a non-empty list")

    folds, names = [], set()
    for entry in supplied_folds:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each fold must have a unique, non-empty name")
        fold = {"name": name}
        for segment in _SEGMENTS:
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


def _fold_dataset(dataset_config: dict, raw: pd.DataFrame, fold: dict):
    dataset_config = deepcopy(dataset_config)
    dataset_kwargs = dataset_config["kwargs"]
    handler_kwargs = dataset_kwargs["handler"]["kwargs"]
    # Keep all available lookback rows, including those before the train segment.
    end = pd.Timestamp(fold["test"][1])
    stop = raw.index.get_level_values("datetime").searchsorted(end, side="right")
    handler_kwargs["data_loader"] = _FoldDataLoader(raw.iloc[:stop])
    handler_kwargs["end_time"] = fold["test"][1]
    for group in ("shared_processors", "infer_processors", "learn_processors"):
        processors = handler_kwargs.get(group, [])
        for i, processor in enumerate(processors):
            name = processor if isinstance(processor, str) else processor["class"]
            if name.rsplit(".", 1)[-1] == "RobustZScoreNorm":
                if isinstance(processor, str):
                    processor = processors[i] = {"class": processor}
                processor.setdefault("kwargs", {}).update(
                    fit_start_time=fold["train"][0], fit_end_time=fold["train"][1]
                )
    dataset_kwargs["handler"] = DataHandlerLP(**handler_kwargs)
    dataset_kwargs["segments"] = {segment: fold[segment] for segment in _SEGMENTS}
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

    per_fold = {}
    for fold in folds:
        start, end = fold["test"]
        dates = execution_dates.loc[start:end]
        per_fold[fold["name"]] = {
            "test_dates": len(dates),  # Number of distinct out-of-sample signal dates.
            "report_dates": int(dates.isin(report.index).sum()),
            **_rank_ic_metrics(rank_ic.loc[start:end]),
            **_rank_ic_metrics(resid_rank_ic.loc[start:end], "resid_"),
            **_portfolio_metrics(report.reindex(dates)),
        }
    return {
        "folds": folds,
        "seeds": seeds,
        "overall": {
            **_rank_ic_metrics(rank_ic),
            **_rank_ic_metrics(resid_rank_ic, "resid_"),
            **_portfolio_metrics(report),
        },
        "per_fold": per_fold,
    }


def evaluate(config_path: str):
    config = YAML(typ="safe", pure=True).load(render_template(config_path))
    sys_config(config, config_path)
    folds, seeds = _parse_multi_fold(config.get("multi_fold"))
    _init_qlib(config)
    logger = get_module_logger("multi_fold_eval")

    task = config["task"]
    dataset_config = task["dataset"]
    handler = dataset_config["kwargs"]["handler"]["kwargs"]
    data_range = {**config.get("data_handler_config", {}), **handler}
    loader = init_instance_by_config(handler["data_loader"], default_module="qlib.data.dataset.loader")
    raw = _ordered_panel(loader.load(data_range["instruments"], data_range["start_time"], data_range["end_time"]))

    with R.start(experiment_name=config.get("experiment_name", "workflow")):
        _log_task_info(task)
        recorder = R.get_recorder()
        fold_scores, fold_labels, fold_residuals = [], [], []
        for fold in folds:
            dataset = _fold_dataset(dataset_config, raw, fold)
            seed_scores = []
            for seed in seeds:
                model = _seeded_model(task["model"], seed)
                # Use QLib's logging stream to keep the marker ordered with training output.
                logger.info(f"Multi-fold run: fold={fold['name']}; seed={seed}")
                if "reweighter" in task:
                    auto_filter_kwargs(model.fit)(dataset, reweighter=task["reweighter"])
                else:
                    model.fit(dataset)
                # QLib models use the test segment by default. GeneralPTNN has no segment keyword.
                prediction = _ordered_panel(_single_column(model.predict(dataset), "score"))
                if np.isinf(prediction.to_numpy(dtype=float, na_value=np.nan)).any():
                    raise ValueError(f"Fold {fold['name']} seed {seed} produced infinite predictions")
                if not prediction.notna().any():
                    raise ValueError(f"Fold {fold['name']} seed {seed} produced no finite predictions")
                seed_scores.append(prediction)
            scores = _ordered_panel(_blend_predictions(seed_scores))
            labels = _single_column(SignalRecord.generate_label(dataset), "label")
            if scores.empty or not scores.index.isin(labels.index).all():
                raise ValueError(f"Fold {fold['name']} predictions must belong to its raw test sample")
            residuals = dataset.handler.fetch(slice(*fold["test"]), col_set="label", data_key=DataHandlerLP.DK_L)
            fold_scores.append(scores)
            fold_labels.append(labels.reindex(scores.index))
            fold_residuals.append(_single_column(residuals, "label").reindex(scores.index))
            del dataset, model
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        scores, labels, residuals = (
            _ordered_panel(pd.concat(parts)) for parts in (fold_scores, fold_labels, fold_residuals)
        )
        if not scores.index.equals(labels.index) or not scores.index.equals(residuals.index):
            raise ValueError("Stitched prediction and label indices differ")
        recorder.save_objects(**{"pred.pkl": scores.to_frame(), "label.pkl": labels.to_frame()})

        records = task.get("record", [])
        for record in [records] if isinstance(records, dict) else records:
            record_type, kwargs = get_callable_kwargs(deepcopy(record), default_module="qlib.workflow.record_temp")
            if record_type is not SignalRecord:
                record_type(recorder=recorder, **kwargs).generate()

        report = recorder.load_object(_PORTFOLIO_REPORT)
        summary = _summary(folds, seeds, scores, labels, residuals, report)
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
