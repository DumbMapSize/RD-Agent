"""Fold-local LightGBM budget selection, aligned with quant-system's final_refit."""

from copy import copy
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean

import numpy as np
import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP


@dataclass(frozen=True)
class TwoStageConfig:
    enabled: bool = False
    monitor: str = "rank_ic_mean"
    secondary_monitor: str | None = "rank_icir"
    candidate_step: int = 5
    smoothing_window: int = 3
    tie_break: str = "median"
    tie_tolerance: float = 0.001
    secondary_tie_tolerance: float = 0.0
    top_quantile: float = 0.2
    min_cross_section: int = 30
    min_monitor_value: float | None = 0.0
    min_secondary_monitor_value: float | None = 0.0
    min_coverage: float | None = 0.8
    max_nan_ratio: float | None = 0.2
    min_labeled_days: int | None = 20
    rank_ic_early_stopping_rounds: int = 50
    rank_ic_min_delta: float = 0.0
    rank_ic_min_rounds: int = 50
    fallback: str = "simple"

    def __post_init__(self):
        for name, minimum in (
            ("candidate_step", 1), ("smoothing_window", 1), ("min_cross_section", 2),
            ("rank_ic_min_rounds", 1), ("rank_ic_early_stopping_rounds", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"multi_fold.two_stage.{name} must be an integer >= {minimum}")
        if type(self.enabled) is not bool:
            raise ValueError("multi_fold.two_stage.enabled must be a boolean")
        if self.tie_break not in ("min", "median") or self.fallback not in ("simple", "error"):
            raise ValueError("Invalid multi_fold.two_stage tie_break or fallback")
        if not 0 < self.top_quantile <= 0.5:
            raise ValueError("multi_fold.two_stage.top_quantile must be in (0, 0.5]")
        for name in ("tie_tolerance", "secondary_tie_tolerance", "rank_ic_min_delta"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"multi_fold.two_stage.{name} must be finite and nonnegative")


def _centered_ranks(values: np.ndarray) -> np.ndarray:
    """Return average-tie ranks centered at their exact mean, (n + 1) / 2."""
    order = np.argsort(values)
    sorted_values = values[order]
    breaks = sorted_values[1:] != sorted_values[:-1]
    if breaks.all():
        sorted_ranks = np.arange(len(values)) - (len(values) - 1) * 0.5
    else:
        boundaries = np.concatenate(([0], np.flatnonzero(breaks) + 1, [len(values)]))
        midpoints = (boundaries[:-1] + boundaries[1:] - len(values)) * 0.5
        sorted_ranks = np.repeat(midpoints, np.diff(boundaries))
    ranks = np.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    return ranks


class PreparedRankSignalMetrics:
    """Align risk-neutralized labels and rank each day's labels once."""

    def __init__(self, labels: pd.Series, index: pd.Index, config: TwoStageConfig):
        if not index.is_unique or not labels.index.is_unique:
            raise ValueError("Rank IC calibration requires unique prediction and label indices")
        self.config = config
        self.compute_spread = "top_bottom_spread" in (config.monitor, config.secondary_monitor)
        self.label_count = len(labels)
        self.non_na_label_count = int(labels.notna().sum())
        aligned = labels.reindex(index)
        self.positions = np.flatnonzero(aligned.notna().to_numpy())
        self.groups = []
        dates = index.get_level_values("datetime").take(self.positions)
        for _, group in pd.Series(self.positions, index=dates).groupby(level=0):
            positions = group.to_numpy()
            values = aligned.iloc[positions].to_numpy(dtype=float)
            label_ranks = _centered_ranks(values)
            scale = 1.0 / (len(values) - 1) if len(values) > 1 else 0.0
            self.groups.append((positions, values, label_ranks, scale, sqrt((label_ranks @ label_ranks) * scale)))

    def compute(self, scores: np.ndarray) -> dict:
        daily_ic, spreads, counts = [], [], []
        for positions, labels, label_ranks, scale, label_std in self.groups:
            values = scores[positions]
            present = ~np.isnan(values)
            count = int(present.sum())
            if count < self.config.min_cross_section:
                continue
            if count != len(values):
                values, labels = values[present], labels[present]
                label_ranks = _centered_ranks(labels)
                scale = 1.0 / (count - 1)
                label_std = sqrt((label_ranks @ label_ranks) * scale)
            counts.append(count)
            if label_std:
                score_ranks = _centered_ranks(values)
                score_std = sqrt((score_ranks @ score_ranks) * scale)
                if score_std:
                    if count <= 2**17:
                        # Half-integer ranks make these dot products exact for this size.
                        # Keep corrcoef's covariance scaling, division order and clipping.
                        ic = ((score_ranks @ label_ranks) * scale) / score_std / label_std
                        daily_ic.append(float(min(max(ic, -1.0), 1.0)))
                    else:
                        ranks = np.column_stack((score_ranks, label_ranks))
                        daily_ic.append(float(np.corrcoef(ranks, rowvar=False)[0, 1]))
            if self.compute_spread:
                bucket = min(max(1, int(count * self.config.top_quantile)), count // 2)
                # Use the same ordering at quantile boundaries as production calibration.
                order = pd.Series(values).sort_values(ascending=False).index.to_numpy()
                spreads.append(float(labels[order[:bucket]].mean() - labels[order[-bucket:]].mean()))
        if not daily_ic:
            return {}
        ic = pd.Series(daily_ic, dtype=float)
        avg = float(ic.mean())
        std = float(ic.std()) if len(ic) > 1 else 0.0
        observations = np.count_nonzero(~np.isnan(scores[self.positions]))
        return {
            "rank_ic_mean": avg,
            "rank_icir": avg / std if std > 0 else 0.0,
            "rank_ic_positive_ratio": float((ic > 0).mean()),
            **({"top_bottom_spread": float(np.mean(spreads))} if self.compute_spread else {}),
            "coverage": float(observations / self.non_na_label_count),
            "nan_ratio": float(1 - observations / self.label_count),
            "labeled_days": len(ic),
            "observation_count": int(observations),
            "avg_cross_section_count": float(np.mean(counts)),
        }


def _metric(metrics: dict, name: str | None) -> float | None:
    value = metrics.get(name)
    return float(value) if value is not None and np.isfinite(value) else None


def _meets_minimum(value: float | None, minimum: float | None) -> bool:
    return minimum is None or (value is not None and value >= minimum)


def _passes_quality(metrics: dict, config: TwoStageConfig) -> bool:
    nan_ratio = _metric(metrics, "nan_ratio")
    return (
        _meets_minimum(_metric(metrics, "coverage"), config.min_coverage)
        and (config.max_nan_ratio is None or (nan_ratio is not None and nan_ratio <= config.max_nan_ratio))
        and _meets_minimum(_metric(metrics, "labeled_days"), config.min_labeled_days)
    )


def _improves_patience(metrics: dict, best: dict, config: TwoStageConfig) -> bool:
    value = _metric(metrics, config.monitor)
    secondary = _metric(metrics, config.secondary_monitor)
    if value is None or not _passes_quality(metrics, config) or not _meets_minimum(value, config.min_monitor_value):
        return False
    if config.secondary_monitor and not _meets_minimum(secondary, config.min_secondary_monitor_value):
        return False
    best_value = _metric(best, config.monitor)
    if best_value is None or value > best_value + config.rank_ic_min_delta:
        return True
    best_secondary = _metric(best, config.secondary_monitor)
    return abs(value - best_value) <= config.tie_tolerance and secondary is not None and (
        best_secondary is None or secondary > best_secondary + config.secondary_tie_tolerance
    )


def _select_rounds(candidates: list[tuple[int, dict]], config: TwoStageConfig) -> int | None:
    scores = []
    for iteration, metrics in sorted(candidates, key=lambda item: item[0]):
        primary = _metric(metrics, config.monitor)
        if iteration >= config.rank_ic_min_rounds and primary is not None and _passes_quality(metrics, config):
            scores.append((iteration, primary, _metric(metrics, config.secondary_monitor)))
    if not scores:
        return None
    if config.secondary_monitor and config.min_secondary_monitor_value is not None:
        if any(secondary is None for _, _, secondary in scores):
            return None
    if 1 < config.smoothing_window <= len(scores):
        half = config.smoothing_window // 2
        smoothed = []
        for i, (iteration, _, _) in enumerate(scores):
            neighbors = scores[max(0, i - half):i + half + 1]
            secondary_values = [secondary for _, _, secondary in neighbors if secondary is not None]
            smoothed.append((
                iteration, mean(primary for _, primary, _ in neighbors),
                mean(secondary_values) if secondary_values else None,
            ))
        scores = smoothed
    best = max(primary for _, primary, _ in scores)
    if not _meets_minimum(best, config.min_monitor_value):
        return None
    tied = [
        (iteration, secondary) for iteration, primary, secondary in scores if primary >= best - config.tie_tolerance
    ]
    with_secondary = [(iteration, secondary) for iteration, secondary in tied if secondary is not None]
    if with_secondary:
        best_secondary = max(secondary for _, secondary in with_secondary)
        if not _meets_minimum(best_secondary, config.min_secondary_monitor_value):
            return None
        tied = [
            (iteration, secondary)
            for iteration, secondary in with_secondary
            if secondary >= best_secondary - config.secondary_tie_tolerance
        ]
    return tied[len(tied) // 2 if config.tie_break == "median" else 0][0]


class _PrefixMismatch(Exception):
    """Earlier unverified predictions may have changed the patience decision."""


def _leaf_values(tree: dict) -> np.ndarray:
    values = np.empty(tree["num_leaves"], dtype=np.float64)
    branches = [tree["tree_structure"]]
    while branches:
        node = branches.pop()
        if "leaf_value" in node:
            values[node.get("leaf_index", 0)] = node["leaf_value"]
        else:
            branches.extend((node["left_child"], node["right_child"]))
    return values


class PrefixPredictor:
    """Score new GBDT trees in the native leaf-value summation order."""

    def __init__(self, features: np.ndarray, predict_kwargs: dict, check_interval: int = 50):
        self.features = features
        self.predict_kwargs = predict_kwargs
        self.check_interval = check_interval
        self.count = 0
        self.checked_count = 0
        self.scores = np.zeros(len(features), dtype=np.float64)
        self.native_only = False
        self.used_unverified = False

    def predict(self, booster, iteration: int, *, verify: bool = False) -> np.ndarray:
        count = min(iteration, booster.current_iteration())
        if self.native_only or count < self.count:
            return booster.predict(self.features, num_iteration=iteration, **self.predict_kwargs)
        start = self.count
        if start < count:
            added = count - start
            leaves = booster.predict(
                self.features, pred_leaf=True, start_iteration=start, num_iteration=added, **self.predict_kwargs
            ).reshape(len(self.features), added)
            trees = booster.dump_model(start_iteration=start, num_iteration=added)["tree_info"]
            for i, tree in enumerate(trees):
                self.scores += _leaf_values(tree)[leaves[:, i]]
            self.count = count
        if count == self.checked_count and count > 0:
            return self.scores.copy()
        if start == 0 or verify or count - self.checked_count >= self.check_interval:
            native = booster.predict(self.features, num_iteration=iteration, **self.predict_kwargs)
            if not np.array_equal(native, self.scores):
                if self.used_unverified:
                    raise _PrefixMismatch
                self.native_only = True
                return native
            self.checked_count = count
        elif count > self.checked_count:
            self.used_unverified = True
        return self.scores.copy()


def _calibration_dataset(dataset, evaluator):
    if not evaluator.label_count:
        # There is no validation loss if DropnaLabel removed the entire validation set.
        dataset = copy(dataset)
        dataset.segments = {"train": dataset.segments["train"]}
    return dataset


def _validation_data(dataset, config):
    feature = dataset.prepare("valid", col_set="feature", data_key=DataHandlerLP.DK_I)
    labels = dataset.prepare("valid", col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0]
    return feature.to_numpy(), PreparedRankSignalMetrics(labels, feature.index, config)


@dataclass(frozen=True)
class PreparedCalibration:
    features: np.ndarray
    evaluator: PreparedRankSignalMetrics
    arrays: tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None, str], ...]


def prepare_calibration(model, dataset, config: TwoStageConfig) -> PreparedCalibration:
    features, evaluator = _validation_data(dataset, config)
    # QLib has created Python Dataset wrappers only. LightGBM builds the bins
    # later, using this seed's training parameters, including data_random_seed.
    unconstructed = model._prepare_data(_calibration_dataset(dataset, evaluator))
    arrays = tuple((data.data, data.label, data.weight, name) for data, name in unconstructed)
    return PreparedCalibration(features, evaluator, arrays)


def _calibration_candidates(model, dataset, features, evaluator, config, reweighter, *, use_prefix, arrays=None):
    import lightgbm as lgb
    from lightgbm.basic import _ConfigAliases

    if arrays is None:
        data = model._prepare_data(_calibration_dataset(dataset, evaluator), reweighter)
    else:
        data = [(lgb.Dataset(x, label=y, weight=w), name) for x, y, w, name in arrays]
    datasets, names = zip(*data)
    params = {key: value for key, value in model.params.items() if key not in _ConfigAliases.get("early_stopping_round")}
    predict_kwargs = {"num_threads": params["num_threads"]} if params.get("num_threads") is not None else {}
    prefix = PrefixPredictor(features, predict_kwargs) if use_prefix else None
    candidates, history = [], {}
    best_iteration, best_metrics, best_scores = None, {}, None

    def rank_ic_callback(env):
        nonlocal best_iteration, best_metrics, best_scores
        iteration = env.iteration + 1
        last = iteration >= env.end_iteration
        if (iteration % config.candidate_step and not last) or not evaluator.positions.size:
            return
        if prefix is None:
            predictions = env.model.predict(features, num_iteration=iteration, **predict_kwargs)
        else:
            predictions = prefix.predict(env.model, iteration, verify=last)
        metrics = evaluator.compute(predictions)
        candidates.append((iteration, metrics))
        if iteration >= config.rank_ic_min_rounds and _improves_patience(metrics, best_metrics, config):
            best_iteration = iteration
            best_metrics = metrics
            best_scores = list(env.evaluation_result_list or [])
        patience = config.rank_ic_early_stopping_rounds
        if patience and best_iteration is not None and iteration - best_iteration >= patience:
            if prefix is not None and not last:
                prefix.predict(env.model, iteration, verify=True)
            raise lgb.callback.EarlyStopException(best_iteration - 1, best_scores)

    rank_ic_callback.order = 35
    booster = lgb.train(
        params, datasets[0], num_boost_round=model.num_boost_round, valid_sets=list(datasets[1:]),
        valid_names=list(names[1:]), keep_training_booster=True,
        callbacks=[lgb.log_evaluation(period=20), lgb.record_evaluation(history), rank_ic_callback],
    )
    valid_loss = np.asarray(next(iter(history.get("valid", {}).values()), []), dtype=float)
    finite = np.flatnonzero(np.isfinite(valid_loss))
    native_rounds = int(finite[np.argmin(valid_loss[finite])]) + 1 if finite.size else booster.current_iteration()
    return candidates, native_rounds


def calibrate(
    model, dataset, config: TwoStageConfig, reweighter=None, *, prepared: PreparedCalibration | None = None,
) -> tuple[int, bool]:
    from lightgbm.basic import _choose_param_value

    if prepared is None:
        features, evaluator = _validation_data(dataset, config)
        data_kwargs = {}
    else:
        features, evaluator = prepared.features, prepared.evaluator
        data_kwargs = {"arrays": prepared.arrays}
    # DART can rewrite previous trees and RF averages predictions. Score them natively.
    use_prefix = _choose_param_value("boosting", model.params, "gbdt")["boosting"] == "gbdt"
    try:
        candidates, native_rounds = _calibration_candidates(
            model, dataset, features, evaluator, config, reweighter, use_prefix=use_prefix, **data_kwargs,
        )
    except _PrefixMismatch:
        # Recompute patience and selection with native scores after any late mismatch.
        candidates, native_rounds = _calibration_candidates(
            model, dataset, features, evaluator, config, reweighter, use_prefix=False, **data_kwargs,
        )
    selected = _select_rounds(candidates, config)
    if selected is not None:
        return selected, False
    if config.fallback == "error":
        raise RuntimeError("Rank IC training budget selection found no eligible candidate")
    return native_rounds, True


def final_refit_config(model_config: dict, rounds: int) -> dict:
    from lightgbm.basic import _ConfigAliases

    aliases = _ConfigAliases.get("num_iterations") | _ConfigAliases.get("early_stopping_round")
    kwargs = {key: value for key, value in model_config.get("kwargs", {}).items() if key not in aliases}
    return {**model_config, "kwargs": {**kwargs, "num_boost_round": rounds, "early_stopping_rounds": 0}}


def feature_importance(model, columns: pd.Index) -> pd.DataFrame:
    """Map QLib's unnamed LightGBM feature arrays to the training schema."""
    importance = pd.DataFrame({
        kind: model.model.feature_importance(importance_type=kind) for kind in ("gain", "split")
    }, index=columns, dtype=float)
    # An unsplit booster contributes zero share for every feature.
    return importance.div(importance.sum().replace(0, 1))
