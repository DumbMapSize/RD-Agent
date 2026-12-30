import hashlib
import json
import random
import re
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import date, datetime
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow.tracking import MlflowClient
from qlib.contrib.data.loader import Alpha158DL
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.model.gbdt import LGBModel
from qlib.data.dataset import DatasetH, TSDatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import StaticDataLoader
from qlib.data.dataset.processor import Processor, RobustZScoreNorm
from qlib.workflow import record_temp
from qlib.workflow.recorder import MLflowRecorder
from scipy.stats import rankdata

from rdagent.scenarios.qlib.developer.feedback import _comparison_evidence, _experiment_evidence
from rdagent.scenarios.qlib.experiment import feature_processors, lightgbm_two_stage as lgbm
from rdagent.scenarios.qlib.experiment import multi_fold_eval as multi, rolling_schedule as rolling, workspace
from rdagent.scenarios.qlib.experiment.feature_processors import (
    DEFAULT_LIQUIDITY_EXPRESSION,
    Alpha158CoreDL,
    CSRiskNeutralizeLabel,
    Float64Features,
)
from rdagent.utils.env import EnvResult

FOLDS = [
    {"name": "first", "train": ["2026-01-05", "2026-01-06"], "valid": ["2026-01-07", "2026-01-07"],
     "test": ["2026-01-08", "2026-01-09"]},
    {"name": "second", "train": ["2026-01-05", "2026-01-07"], "valid": ["2026-01-08", "2026-01-09"],
     "test": ["2026-01-12", "2026-01-13"]},
]
TEMPLATE_DIR = Path(multi.__file__).parent
TEMPLATES = sorted(TEMPLATE_DIR.glob("*_template/conf*.yaml"))


S5_REGRESSION_SCHEDULE = {
    "test_start": "2022-03-01",
    "test_end": "2026-09-10",
    "step_trading_days": 60,
    "window_years": 3,
    "valid_months": 12,
    "purge_trading_days": 2,
    "label_horizon": 2,
}


@pytest.fixture(scope="module")
def cn_calendar():
    path = Path("~/.qlib/qlib_data/cn_data/calendars/day.txt").expanduser()
    if not path.is_file():
        pytest.skip("The cn_data calendar is unavailable")
    return rolling.daily_calendar(path.read_text().splitlines())


def test_historical_s5_schedule_matches_original_fold_digest(cn_calendar):
    folds = rolling.resolve_rolling_folds(S5_REGRESSION_SCHEDULE, cn_calendar)
    assert len(folds) == 19
    # Digest of the explicit S5 list at 12029f3, using the feedback evidence format.
    digest = hashlib.sha256(json.dumps({"folds": folds}, sort_keys=True).encode()).hexdigest()
    assert digest == "ab4bad003804d5c95760629ff9ab0504a2dd973db3fa73a7e6c673aeee2f1378"


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_templates_share_a_self_contained_rolling_schedule(path, cn_calendar):
    assert len(TEMPLATES) == 5
    config = yaml.safe_load(multi.render_template(str(path)))
    schedule, seeds = multi._parse_multi_fold(config["multi_fold"])
    baseline = yaml.safe_load(TEMPLATES[0].read_text())
    assert schedule == rolling.parse_rolling_schedule(baseline["multi_fold"]["schedule"])
    folds = rolling.resolve_rolling_folds(schedule, cn_calendar)
    bounds = rolling.rolling_date_bounds(folds, schedule["label_horizon"], cn_calendar)
    rolling.validate_rolling_dates(config, bounds)

    is_lgbm = config["task"]["model"]["class"] == "LGBModel"
    assert seeds == ([42, 123, 2024, 7, 101, 999, 17, 256, 4096] if is_lgbm else [42])
    assert multi._parse_eval_topks(config["multi_fold"]) == [20, 30]
    assert multi._parse_two_stage(config["multi_fold"]).enabled is is_lgbm
    if is_lgbm:
        assert config["task"]["model"]["kwargs"]["deterministic"] is True
        assert config["multi_fold"]["two_stage"] == asdict(lgbm.TwoStageConfig(enabled=True))
    else:
        assert "two_stage" not in config["multi_fold"]
    assert config["multi_fold"]["blend"] == "rank_avg"
    assert config["port_analysis_config"] == baseline["port_analysis_config"]
    assert {
        name: list(map(str, dates)) for name, dates in config["task"]["dataset"]["kwargs"]["segments"].items()
    } == {key: folds[-1][key] for key in rolling.SEGMENTS}
    handler = config["data_handler_config"]
    norm, = (item["kwargs"] for item in handler["infer_processors"] if item["class"] == "RobustZScoreNorm")
    assert [str(norm["fit_start_time"]), str(norm["fit_end_time"])] == folds[-1]["train"]
    assert str(handler["start_time"]) == str(baseline["data_handler_config"]["start_time"])
    assert str(handler["end_time"]) == bounds["label_maturity_end"]
    prompts = yaml.safe_load((TEMPLATE_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    last_days = len(cn_calendar[cn_calendar.slice_indexer(*folds[-1]["test"])])
    for key in rolling.PROMPT_SETTINGS:
        assert f"{len(folds)} contiguous test folds" in prompts[key]
        assert f"({last_days} in the last fold)" in prompts[key]
        assert re.findall(r"\d{4}-\d{2}-\d{2}", prompts[key]) == [folds[0]["test"][0], folds[-1]["test"][1]]


@pytest.mark.parametrize(("change", "error"), [
    ({"step_trading_days": True}, "step_trading_days"),
    ({"step_trading_days": 0}, "step_trading_days"),
    ({"window_years": -3}, "window_years"),
    ({"valid_months": "12"}, "valid_months"),
    ({"label_horizon": 2.0}, "label_horizon"),
    ({"purge_trading_days": 1}, "at least label_horizon"),
    ({"test_start": "20220910"}, "YYYY-MM-DD"),
    ({"test_start": datetime(2022, 3, 1)}, "YYYY-MM-DD"),
    ({"test_end": "2022-01-01"}, "on or before"),
    ({"unknown": 1}, "unknown"),
])
def test_schedule_schema_rejected_before_qlib_initialization(tmp_path, monkeypatch, change, error):
    path = tmp_path / "config.yaml"
    schedule = S5_REGRESSION_SCHEDULE | change
    path.write_text(yaml.safe_dump({"multi_fold": {"schedule": schedule, "seeds": [42]}}))
    init = Mock()
    monkeypatch.setattr(multi, "_init_qlib", init)
    with pytest.raises(ValueError, match=error):
        multi.evaluate(str(path))
    init.assert_not_called()


@pytest.mark.parametrize("spec", [{}, {"folds": FOLDS, "schedule": None}])
def test_multi_fold_requires_exactly_one_mode(spec):
    with pytest.raises(ValueError, match="exactly one"):
        multi._parse_multi_fold({"seeds": [42], **spec})


@pytest.mark.parametrize("schedule", [None, [], {"test_start": "2022-01-01"}])
def test_schedule_requires_a_complete_mapping(schedule):
    with pytest.raises(ValueError, match="schedule"):
        rolling.parse_rolling_schedule(schedule)


def test_rolling_boundaries_across_holidays_leap_day_and_short_last_fold():
    calendar = pd.bdate_range("2018-01-01", "2024-03-08").drop(pd.Timestamp("2024-03-04"))
    schedule = S5_REGRESSION_SCHEDULE | {
        "test_start": date(2024, 3, 2), "test_end": "2024-03-07", "step_trading_days": 2,
    }
    folds = rolling.resolve_rolling_folds(schedule, calendar)
    assert folds == [
        {"name": "F01_202403", "train": ["2021-03-01", "2023-02-23"],
         "valid": ["2023-02-28", "2024-02-29"], "test": ["2024-03-05", "2024-03-06"]},
        {"name": "F02_202403", "train": ["2021-03-05", "2023-03-01"],
         "valid": ["2023-03-06", "2024-03-05"], "test": ["2024-03-07", "2024-03-07"]},
    ]
    with pytest.raises(ValueError, match="label maturity"):
        rolling.rolling_date_bounds(folds, schedule["label_horizon"], calendar)
    assert rolling.rolling_date_bounds(folds, 2, calendar.append(pd.DatetimeIndex(["2024-03-11"]))) == {
        "first_train": "2021-03-01", "label_maturity_end": "2024-03-11",
        "backtest": {"start_time": "2024-03-06", "end_time": "2024-03-08"},
    }


@pytest.mark.parametrize(("start", "end", "change", "error"), [
    ("2018-01-01", "2024-03-09", {"test_start": "2024-03-02", "test_end": "2024-03-03"}, "no trading sessions"),
    ("2018-01-01", "2024-03-08", {"test_end": "2024-03-11"}, "does not cover"),
    ("2024-03-01", "2024-03-08", {"test_start": "2024-03-01"}, "history for label_horizon"),
    ("2022-01-01", "2024-03-08", {}, "full rolling window"),
    ("2021-03-01", "2024-03-08", {"purge_trading_days": 600}, "history for the purge"),
    ("2018-01-01", "2024-03-08", {"window_years": 1}, "empty train"),
])
def test_rolling_schedule_rejects_unavailable_or_empty_segments(start, end, change, error):
    calendar = pd.bdate_range(start, end)
    spec = S5_REGRESSION_SCHEDULE | {"test_start": "2024-03-05", "test_end": "2024-03-07"} | change
    with pytest.raises(ValueError, match=error):
        rolling.resolve_rolling_folds(spec, calendar)


@pytest.mark.parametrize("calendar", [
    [], ["2024-01-02", "2024-01-02"], ["2024-01-03", "2024-01-02"],
    ["NaT"], ["2024-01-02T00:00Z"], ["2024-01-02 01:00"],
])
def test_rolling_schedule_rejects_invalid_calendars(calendar):
    with pytest.raises(ValueError, match="Trading calendar"):
        rolling.resolve_rolling_folds(S5_REGRESSION_SCHEDULE, calendar)


@pytest.mark.parametrize(("target", "field", "error"), [
    ("handler", "start_time", "must cover"),
    ("handler", "end_time", "must cover"),
    ("backtest", "start_time", "stitched execution"),
    ("backtest", "end_time", "stitched execution"),
])
def test_runtime_rejects_inconsistent_schedule_dates(cn_calendar, tmp_path, monkeypatch, target, field, error):
    config = yaml.safe_load(TEMPLATES[0].read_text())
    schedule = config["multi_fold"]["schedule"]
    folds = rolling.resolve_rolling_folds(schedule, cn_calendar)
    bounds = rolling.rolling_date_bounds(folds, schedule["label_horizon"], cn_calendar)
    if target == "handler":
        too_late = pd.Timestamp(bounds["first_train"]) + pd.Timedelta(days=1)
        too_early = pd.Timestamp(bounds["label_maturity_end"]) - pd.Timedelta(days=1)
        config["data_handler_config"][field] = (too_late if field == "start_time" else too_early).date()
    else:
        config["port_analysis_config"]["backtest"][field] = (pd.Timestamp(bounds["backtest"][field]) + pd.Timedelta(days=1)).date()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(multi, "_init_qlib", Mock())
    monkeypatch.setattr(multi, "D", SimpleNamespace(calendar=Mock(return_value=cn_calendar)))
    loader = Mock()
    monkeypatch.setattr(multi, "init_instance_by_config", loader)
    with pytest.raises(ValueError, match=error):
        multi.evaluate(str(path))
    loader.assert_not_called()


@pytest.mark.parametrize("topks", [[], [20, 20], [True], [0], [20.0], "20"])
def test_invalid_eval_topks(topks):
    with pytest.raises(ValueError, match="eval_topks"):
        multi._parse_eval_topks({"eval_topks": topks})


@pytest.mark.parametrize("options", [False, {"enabled": "true"}, {"candidate_step": 0}, {"smoothing_window": True}])
def test_invalid_two_stage_options(options):
    with pytest.raises(ValueError, match="two_stage"):
        multi._parse_two_stage({"two_stage": options})


@pytest.mark.parametrize(("change", "error"), [
    (lambda spec: spec.update(folds=[]), "folds"),
    (lambda spec: spec.update(seeds=[]), "seeds"),
    (lambda spec: spec.update(seeds=[True]), "seeds"),
    (lambda spec: spec.update(blend="mean"), "blend"),
    (lambda spec: spec["folds"][0].update(valid=["2026-01-06", "2026-01-07"]), "strictly ordered"),
    (lambda spec: spec["folds"][0].update(valid=["2026-01-07", "2026-01-08"]), "strictly ordered"),
    (lambda spec: spec["folds"][0].update(test=["2026-01-09", "2026-01-08"]), "before its end"),
    (lambda spec: spec["folds"][0].update(train=["invalid", "2026-01-06"]), "ISO dates"),
    (lambda spec: spec["folds"].reverse(), "non-overlapping"),
    (lambda spec: spec["folds"][0].update(test=["2026-01-08", "2026-01-12"]), "non-overlapping"),
    (lambda spec: spec["folds"][1].update(name="first"), "unique"),
])
def test_invalid_multi_fold_configs(change, error):
    spec = {"folds": deepcopy(FOLDS), "seeds": [42]}
    change(spec)
    with pytest.raises(ValueError, match=error):
        multi._parse_multi_fold(spec)


def test_tracking_uri_precedence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    init = Mock()
    monkeypatch.setattr(multi.qlib, "init", init)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    multi._init_qlib({"qlib_init": {}})
    assert init.call_args.kwargs["exp_manager"]["kwargs"]["uri"] == (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.test")
    multi._init_qlib({"qlib_init": {}})
    assert init.call_args.kwargs["exp_manager"]["kwargs"]["uri"] == "http://example.test"
    manager = {"class": "Manager", "kwargs": {"uri": "file:/explicit"}}
    multi._init_qlib({"qlib_init": {"exp_manager": manager}})
    init.assert_called_with(exp_manager=manager)


@pytest.mark.parametrize(("yaml_source", "multi_fold"), [
    (None, False),
    ("task: {model: LGBModel}", False),
    ("multi_fold: {}\ntask: {}", True),
    ("multi_fold:\n  schedule: {test_start: 2026-01-01}\n", True),
    ("task:\n  class: {{ dataset_cls }}\nmulti_fold:\n  seeds: [42]\n", True),
    ("task:\n  class: {{ dataset_cls }}\n{% if enable_multi_fold %}multi_fold: {seeds: [42]}{% endif %}", True),
])
def test_workspace_routing_preserves_legacy_qrun(tmp_path, monkeypatch, yaml_source, multi_fold):
    env = Mock()
    env.run.return_value = EnvResult("command failed", 12, 0.1)
    monkeypatch.setattr(workspace, "MODEL_COSTEER_SETTINGS", SimpleNamespace(env_type="conda"))
    monkeypatch.setattr(workspace, "QlibCondaEnv", lambda conf: env)
    monkeypatch.setattr(workspace, "logger", Mock())
    ws = object.__new__(workspace.QlibFBWorkspace)
    ws.workspace_path = tmp_path
    if yaml_source is not None:
        (tmp_path / "replay.yaml").write_text(yaml_source)
    ws.execute("replay.yaml", {"dataset_cls": "TSDatasetH", "enable_multi_fold": "1"})
    command = "python -m rdagent.scenarios.qlib.experiment.multi_fold_eval" if multi_fold else "qrun"
    assert env.run.call_args.kwargs["entry"] == f"{command} replay.yaml"


def test_daily_seed_blend_handles_ties_and_missing_values():
    dates = pd.to_datetime(["2026-01-08", "2026-01-09"])
    index = pd.MultiIndex.from_product([dates, list("abcd")], names=["datetime", "instrument"])
    one = pd.Series([1., 1., 3., np.nan, 4., 1., 1., np.nan], index=index, name="score")
    two = pd.Series([6., 3., np.nan, np.nan, 1., 2., 3., np.nan], index=index, name="score")
    assert multi._blend_predictions([one]) is one
    np.testing.assert_allclose(
        multi._blend_predictions([one, two]),
        [0.75, 0.5, 1., np.nan, 2 / 3, 7 / 12, 0.75, np.nan],
    )


@pytest.mark.parametrize("missing_count", [1, 2])
def test_fold_summary_marks_portfolio_metrics_unavailable_when_report_dates_are_missing(monkeypatch, missing_count):
    dates = pd.bdate_range("2026-01-08", "2026-01-14")
    monkeypatch.setattr(multi, "D", SimpleNamespace(calendar=lambda **kwargs: dates))
    index = pd.MultiIndex.from_product([dates[:-1], list("abc")], names=["datetime", "instrument"])
    scores = pd.Series(np.tile([1., 2., 3.], len(dates) - 1), index=index)
    report = pd.DataFrame(
        {"return": [.01, .02, -.01, .03], "bench": 0., "cost": 0.001}, index=dates[1:]
    ).iloc[missing_count:]

    summary = multi._summary(FOLDS, [42], scores, scores, scores, report)

    first, second = (summary["per_fold"][fold["name"]] for fold in FOLDS)
    assert first["test_dates"] == second["test_dates"] == 2
    assert first["report_dates"] == 2 - missing_count and second["report_dates"] == 2
    assert first["rank_ic"] == pytest.approx(1)
    for key in ("ann_excess_return_with_cost", "information_ratio_with_cost", "max_drawdown_with_cost"):
        assert first[key] is None and second[key] is not None


@pytest.mark.parametrize(("dataset_type", "seeds", "invalid_seed", "invalid_mode", "two_stage"), [
    ("DatasetH", [42, 123], None, None, False),
    ("DatasetH", [42, 123], None, None, True),
    ("TSDatasetH", [42], None, None, True),
    ("DatasetH", [42, 123], 123, "all_nan", False),
    ("DatasetH", [42, 123], 123, "pos_inf", False),
    ("DatasetH", [42, 123], 123, "neg_inf", False),
])
def test_multi_fold_evaluation(tmp_path, monkeypatch, capsys, dataset_type, seeds, invalid_seed, invalid_mode, two_stage):
    refit = two_stage and dataset_type == "DatasetH"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("_QLIB_RDAGENT_EXECUTION_ID", "synthetic-evaluation")
    monkeypatch.setenv("dataset_class", dataset_type)
    monkeypatch.setattr(MLflowRecorder, "_log_uncommitted_code", lambda self: None)
    monkeypatch.setattr(record_temp.SignalRecord, "generate", Mock(side_effect=AssertionError("unexpected record")))
    dates = pd.bdate_range("2026-01-02", "2026-01-16")
    monkeypatch.setattr(multi, "D", SimpleNamespace(calendar=lambda **kwargs: dates))
    index = pd.MultiIndex.from_product([dates, list("abcd")], names=["datetime", "instrument"])
    raw = pd.DataFrame(
        {("feature", "risk"): np.arange(len(index), dtype=float),
         ("label", "LABEL0"): np.tile([1., 4., 2., 3.], len(dates))},
        index=index,
    )
    raw.loc[(dates[4], "d"), ("label", "LABEL0")] = np.nan
    original = raw.copy()
    load = Mock(return_value=raw)
    children = [StaticDataLoader(raw[[("feature", "risk")]])] if two_stage else []
    monkeypatch.setattr(multi, "TestLoader", lambda: SimpleNamespace(load=load, data_loader_l=children), raising=False)
    models, calls, residuals = [], [], []

    def calibrate(model, dataset, options, reweighter):
        fold = next(fold for fold in FOLDS if fold["test"] == dataset.segments["test"])
        assert dataset.segments == {name: fold[name] for name in ("train", "valid", "test")}
        assert options.enabled
        assert not hasattr(model, "fit_dataset")
        test = slice(*fold["test"])
        residuals.append(dataset.handler.fetch(test, col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0])
        return (50, False) if model.seed == 42 else (65, True)

    calibration = Mock(side_effect=calibrate if refit else AssertionError("unexpected calibration"))
    monkeypatch.setattr(lgbm, "calibrate", calibration)

    fits = []
    original_fit = RobustZScoreNorm.fit

    def fit_normalizer(self, frame):
        fits.append((str(self.fit_start_time), str(self.fit_end_time), frame.index.get_level_values("datetime").max()))
        original_fit(self, frame)

    monkeypatch.setattr(RobustZScoreNorm, "fit", fit_normalizer)

    class TestModel:
        def fit(self, dataset, **kwargs):
            self.fit_dataset = dataset
            fold = next(fold["name"] for fold in FOLDS if fold["test"] == dataset.segments["test"])
            marker = f"Multi-fold run: fold={fold}; seed={self.seed}"
            assert re.search(
                rf" INFO - qlib\.multi_fold_eval - \[multi_fold_eval\.py:\d+\] - {re.escape(marker)}$",
                capsys.readouterr().err,
                re.MULTILINE,
            )
            raw_index = dataset.handler.fetch(data_key=DataHandlerLP.DK_R).index
            expected_start = dates[0] if dataset_type == "TSDatasetH" else pd.Timestamp(dataset.segments["train"][0])
            assert raw_index.get_level_values("datetime").min() == expected_start
            assert raw_index.get_level_values("datetime").max() == pd.Timestamp(dataset.segments["test"][1])
            if refit:
                spec = next(spec for spec in FOLDS if spec["name"] == fold)
                assert dataset.segments == {"train": [spec["train"][0], spec["valid"][1]], "test": spec["test"]}
                assert kwargs == {"num_boost_round": 50 if self.seed == 42 else 65, "early_stopping_rounds": 0}
                self.model = SimpleNamespace(feature_importance=lambda importance_type: [2])
            else:
                assert kwargs == {}
            if dataset_type == "TSDatasetH":
                assert isinstance(dataset, TSDatasetH)
                assert dataset.step_len == 2 and dates[0] in dataset.cal
                np.testing.assert_array_equal(dataset.prepare("train", col_set="feature")[0].shape, (2, 1))
            if not refit:
                test = slice(*dataset.segments["test"])
                residuals.append(dataset.handler.fetch(test, col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0])
            calls.append((random.random(), np.random.rand()))

        def predict(self, dataset):
            assert self.fit_dataset is dataset
            labels = record_temp.SignalRecord.generate_label(dataset)
            if self.seed == invalid_seed and invalid_mode == "all_nan":
                return pd.Series(np.nan, index=labels.index)
            values = [10., 40., 20., 30.] if self.seed == 42 else [20., 20., 30., 40.]
            scores = pd.Series(np.tile(values, len(labels) // 4), index=labels.index)
            if self.seed == invalid_seed and invalid_mode in {"pos_inf", "neg_inf"}:
                scores.iloc[0] = np.inf if invalid_mode == "pos_inf" else -np.inf
            return scores.iloc[::-1]

    class LGBModel(TestModel):
        def __init__(self, **kwargs):
            self.seed = kwargs["seed"]
            models.append(kwargs)

    class GeneralPTNN(TestModel):
        def __init__(self, n_estimators, seed=None):
            self.seed = seed
            models.append({"n_estimators": n_estimators, "seed": seed})

    monkeypatch.setattr(multi, "LGBModel", LGBModel, raising=False)
    monkeypatch.setattr(multi, "GeneralPTNN", GeneralPTNN, raising=False)
    report = pd.DataFrame(
        {"return": [.6, .05, -.02, .03, .01, .9], "bench": np.linspace(.002, .007, 6), "cost": .001},
        index=dates[[4, 5, 6, 7, 8, 9]],
    )
    backtest = Mock(return_value=({"1day": (report, {})}, {}))
    monkeypatch.setattr(record_temp, "normal_backtest", backtest)
    extra_report = report.assign(**{"return": report["return"] * 0.75})
    extra_backtest = Mock(return_value=({"1day": (extra_report, {})}, {}))
    monkeypatch.setattr(multi, "backtest", extra_backtest)

    config = {
        "qlib_init": {"provider_uri": str(tmp_path)},
        "sys": {"rel_path": ["config_modules"]},
        "experiment_name": "ruler",
        "multi_fold": {"folds": FOLDS, "seeds": seeds},
        "data_handler_config": {
            "instruments": "csi300", "start_time": str(dates[0].date()), "end_time": str(dates[-1].date()),
            "data_loader": {"class": "TestLoader", "module_path": multi.__name__},
            "infer_processors": [
                {"class": "Float64Features", "module_path": "rdagent.scenarios.qlib.experiment.feature_processors"},
                {"class": "RobustZScoreNorm", "kwargs": {
                    "fields_group": "feature", "fit_start_time": str(dates[0].date()), "fit_end_time": str(dates[-1].date())
                }},
                {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
            ],
            "learn_processors": [
                {"class": "DropnaLabel"},
                {"class": "CSRiskNeutralizeLabel", "module_path": "rdagent.scenarios.qlib.experiment.feature_processors",
                 "kwargs": {"risk_features": ["risk"], "liquidity_expr": None, "min_cross_section": 2}},
            ],
        },
    }
    config["task"] = {
        "model": {"class": "GeneralPTNN" if dataset_type == "TSDatasetH" else "LGBModel",
                  "module_path": multi.__name__, "kwargs": {"n_estimators": 10}},
        "dataset": {"class": "JINJA_DATASET", "kwargs": {
            "handler": {"class": "DataHandlerLP", "kwargs": config["data_handler_config"]},
            "segments": {}, **({"step_len": 2} if dataset_type == "TSDatasetH" else {}),
        }},
        "record": [
            {"class": "SignalRecord", "kwargs": {"model": "<MODEL>", "dataset": "<DATASET>"}},
            {"class": "SigAnaRecord"},
            {"class": "LimitExpressionPortAnaRecord",
             "module_path": "rdagent.scenarios.qlib.experiment.limit_expression_record",
             "kwargs": {"indicator_analysis_freq": [], "config": {
                 "strategy": {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                              "kwargs": {"signal": "<PRED>", "topk": 20 if refit else 2}},
                 "backtest": {"start_time": str(report.index[0].date()), "end_time": str(report.index[-1].date()),
                              "exchange_kwargs": {"limit_threshold": ["OpeningLimit($limit_rate, 1)",
                                                                       "OpeningLimit($limit_rate, -1)"]}},
             }}},
        ],
    }
    if two_stage:
        config["multi_fold"]["two_stage"] = {"enabled": True}
    if refit:
        config["multi_fold"]["eval_topks"] = [20, 30]
    config_path = tmp_path / "conf.yaml"
    config_path.write_text(yaml.safe_dump(config).replace("JINJA_DATASET", "{{ dataset_class }}"))
    monkeypatch.setattr(multi, "sys_config", Mock(wraps=multi.sys_config))
    if invalid_seed is not None:
        expected_error = (
            f"Fold first seed {invalid_seed} produced no finite predictions"
            if invalid_mode == "all_nan"
            else f"Fold first seed {invalid_seed} produced infinite predictions"
        )
        with pytest.raises(ValueError, match=expected_error):
            multi.evaluate(str(config_path))
        backtest.assert_not_called()
        assert not list((tmp_path / "mlruns").rglob("pred.pkl"))
        return
    recorder = multi.evaluate(str(config_path))
    multi.sys_config.assert_called_once()

    load.assert_called_once_with("csi300", str(dates[0].date()), str(dates[-1].date()))
    pd.testing.assert_frame_equal(raw, original)
    expected_fits = []
    for fold in FOLDS:
        last = pd.Timestamp(fold["test"][1])
        expected_fits.append((*fold["train"], last))
        if refit:
            expected_fits.append((fold["train"][0], fold["valid"][1], last))
    assert fits == expected_fits
    expected_kwargs = []
    for seed in seeds * len(FOLDS):
        kwargs = {"n_estimators": 10, "seed": seed}
        if dataset_type == "DatasetH":
            kwargs.update(feature_fraction_seed=seed, bagging_seed=seed, data_random_seed=seed)
        expected_kwargs.append(kwargs)
        if refit:
            expected_kwargs.append({**{key: val for key, val in kwargs.items() if key != "n_estimators"},
                                    "num_boost_round": 50 if seed == 42 else 65, "early_stopping_rounds": 0})
    assert models == expected_kwargs
    assert calibration.call_count == (len(seeds) * len(FOLDS) if refit else 0)
    assert calls[:len(seeds)] == calls[len(seeds):]
    assert config["task"]["model"]["kwargs"] == {"n_estimators": 10}

    client = MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())
    experiment_id = client.get_experiment_by_name("ruler").experiment_id
    run, = client.search_runs([experiment_id])
    assert run.info.run_id == recorder.id and run.info.status == "FINISHED"
    assert run.data.params["_QLIB_RDAGENT_EXECUTION_ID"] == "synthetic-evaluation"
    assert run.data.params["model.kwargs.n_estimators"] == "10"
    assert run.data.tags["hostname"]
    artifacts = tmp_path / "mlruns" / experiment_id / recorder.id / "artifacts"
    saved_task = pd.read_pickle(artifacts / "task")
    assert saved_task["dataset"]["class"] == dataset_type
    assert pd.read_pickle(artifacts / "config")["task"] == saved_task
    scores = pd.read_pickle(artifacts / "pred.pkl")
    labels = pd.read_pickle(artifacts / "label.pkl")
    expected_index = index[index.get_level_values("datetime").isin(dates[[4, 5, 6, 7]])]
    assert scores.index.equals(labels.index) and scores.index.equals(expected_index)
    expected = [0.3125, 0.6875, 0.625, 0.875] if len(seeds) > 1 else [10., 40., 20., 30.]
    np.testing.assert_allclose(scores["score"], expected * 4)
    pd.testing.assert_series_equal(labels["label"], original[("label", "LABEL0")].reindex(expected_index).rename("label"))
    pd.testing.assert_frame_equal(backtest.call_args.kwargs["strategy"]["kwargs"]["signal"], scores)
    pd.testing.assert_frame_equal(pd.read_pickle(artifacts / multi._PORTFOLIO_REPORT), report)
    assert {"IC", "ICIR", "Rank IC", "Rank ICIR", "1day.excess_return_with_cost.annualized_return"} <= run.data.metrics.keys()

    path = artifacts / "multi_fold_summary.json"
    summary = json.loads(path.read_text())
    json.dumps(summary, allow_nan=False)
    assert summary["folds"] == FOLDS and summary["seeds"] == seeds
    if refit:
        backtest.assert_called_once()
        extra_backtest.assert_called_once()
        primary = backtest.call_args.kwargs
        extra = extra_backtest.call_args.kwargs
        assert extra["strategy"]["class"] == primary["strategy"]["class"] == "HistoricalTopkDropoutStrategy"
        assert primary["strategy"]["kwargs"]["topk"] == 20 and extra["strategy"]["kwargs"]["topk"] == 30
        pd.testing.assert_frame_equal(extra["strategy"]["kwargs"]["signal"], scores)
        assert extra["executor"] == primary["executor"]
        assert extra["exchange_kwargs"] == primary["exchange_kwargs"]
        assert isinstance(extra["exchange_kwargs"]["limit_threshold"], tuple)
        expected = {"20": multi._portfolio_metrics(report), "30": multi._portfolio_metrics(extra_report)}
        assert summary["overall"]["portfolio_by_topk"] == expected
        assert summary["overall"]["k20_30_mean"] == pytest.approx({
            key: (value + expected["30"][key]) / 2 for key, value in expected["20"].items()
        })
        assert summary["overall"]["lgbm_two_stage"] == {
            "median_num_boost_round": 57.5, "min_num_boost_round": 50, "max_num_boost_round": 65,
            "fallback_count": 2, "total_fits": 4,
        }
    else:
        extra_backtest.assert_not_called()
        assert {"lgbm_two_stage", "portfolio_by_topk", "k20_30_mean"}.isdisjoint(summary["overall"])
    if two_stage:
        stats = summary["factor_diagnostics"]["risk"]
        assert stats["lgbm_gain_share"] == stats["lgbm_split_share"] == (1.0 if refit else None)
        assert stats["lgbm_gain_rank"] == (1 if refit else None)
    else:
        assert "factor_diagnostics" not in summary
    assert summary["overall"]["rank_ic"] == pytest.approx(run.data.metrics["Rank IC"])
    if dataset_type == "TSDatasetH":
        assert summary["overall"]["rank_icir"] is None
    assert summary["overall"]["ann_excess_return_with_cost"] == pytest.approx(
        run.data.metrics["1day.excess_return_with_cost.annualized_return"]
    )
    residual = pd.concat(residuals[::len(seeds)])
    assert summary["overall"]["resid_rank_ic"] == pytest.approx(calc_ic(scores["score"], residual)[1].mean())
    assert summary["overall"]["resid_rank_ic"] != pytest.approx(summary["overall"]["rank_ic"])
    for fold, rows in zip(FOLDS, ([1, 2], [3, 4]), strict=True):
        subset = report.iloc[rows]
        metrics = summary["per_fold"][fold["name"]]
        assert metrics["test_dates"] == metrics["report_dates"] == 2
        risk = risk_analysis(subset["return"] - subset["bench"] - subset["cost"], freq="1day")["risk"]
        assert metrics["ann_excess_return_with_cost"] == pytest.approx(risk["annualized_return"])
        assert metrics["information_ratio_with_cost"] == pytest.approx(risk["information_ratio"])
        assert metrics["max_drawdown_with_cost"] == pytest.approx(risk["max_drawdown"])

    report.to_pickle(tmp_path / "ret.pkl")
    exp = SimpleNamespace(experiment_workspace=SimpleNamespace(workspace_path=tmp_path))
    baseline_path = tmp_path / "baseline"
    copytree(artifacts, baseline_path / artifacts.relative_to(tmp_path))
    report.to_pickle(baseline_path / "ret.pkl")
    baseline = SimpleNamespace(experiment_workspace=SimpleNamespace(workspace_path=baseline_path))
    evidence = _experiment_evidence(exp)
    assert evidence["multi_fold"] == summary
    digest = evidence["_samples"]["multi_fold_spec"]
    path.write_text(json.dumps({**summary, "overall": {**summary["overall"], "rank_ic": 0}}))
    assert _experiment_evidence(exp)["_samples"]["multi_fold_spec"] == digest

    changed_seeds = [42] if len(seeds) > 1 else [42, 123, 2024]
    path.write_text(json.dumps({**summary, "seeds": changed_seeds}))
    assert _experiment_evidence(exp)["_samples"]["multi_fold_spec"] == digest
    comparison = json.loads(_comparison_evidence(exp, baseline).splitlines()[-1])
    assert comparison["Current"]["multi_fold"]["seeds"] == changed_seeds
    assert comparison["SOTA"]["multi_fold"]["seeds"] == seeds
    assert comparison["Aligned_samples"]["multi_fold_spec"] is True

    summary["folds"][0]["train"][0] = "2026-01-02"
    path.write_text(json.dumps(summary))
    assert _experiment_evidence(exp)["_samples"]["multi_fold_spec"] != digest
    comparison = json.loads(_comparison_evidence(exp, baseline).splitlines()[-1])
    assert comparison["Aligned_samples"]["multi_fold_spec"] is False

    del summary["folds"]
    path.write_text(json.dumps(summary))
    evidence = _experiment_evidence(exp)
    assert "multi_fold_unavailable_reason" in evidence
    assert "multi_fold_spec" not in evidence["_samples"]

    path.unlink()
    assert "multi_fold" not in _experiment_evidence(exp)
    assert "multi_fold_spec" not in json.loads(_comparison_evidence(exp, exp).splitlines()[-1])["Aligned_samples"]


def test_annual_summary_groups_signals_and_trades_by_their_calendar_year(monkeypatch):
    dates = pd.to_datetime(["2025-12-30", "2025-12-31", "2026-01-05", "2026-01-06", "2026-01-07"])
    monkeypatch.setattr(multi, "D", SimpleNamespace(calendar=lambda **kwargs: dates))
    index = pd.MultiIndex.from_product([dates[:-1], list("abc")], names=["datetime", "instrument"])
    scores = pd.Series(np.tile([1., 2., 3.], 4), index=index)
    labels = scores.copy()
    labels.loc["2026-01-05":] *= -1
    report = pd.DataFrame({"return": [.01, -.02, -.01, -.03], "bench": 0., "cost": .001}, index=dates[1:])
    folds = [{"name": "first", "test": ["2025-12-30", "2025-12-31"]},
             {"name": "second", "test": ["2026-01-05", "2026-01-06"]}]
    summary = multi._summary(folds, [42], scores, labels, labels, report)
    for year, trades, ic in [("2025", 1, 1), ("2026", 3, -1)]:
        metrics = summary["annual"][year]
        assert metrics["test_dates"] == 2 and metrics["report_dates"] == trades
        assert metrics["rank_ic"] == metrics["resid_rank_ic"] == ic
        assert metrics["rank_icir"] is None and metrics["resid_rank_icir"] is None
        assert {k: metrics[k] for k in multi._portfolio_metrics(report)} == multi._portfolio_metrics(report.loc[year])
    first, second = (summary["per_fold"][fold["name"]]["ann_excess_return_with_cost"] for fold in folds)
    assert summary["overall"]["fold_summary"] == {
        "fold_count": 2, "positive_net_excess_folds": 0, "positive_resid_rank_ic_folds": 1,
        "median_fold_ann_excess": (first + second) / 2, "worst_fold_name": "second", "worst_fold_ann_excess": second,
    }
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("base_loader,expected", [
    (Alpha158DL(), ["dynamic"]),
    (Alpha158CoreDL(), ["dynamic", "OPEN0"]),
    (None, ["dynamic", "OPEN0", "ROC5"]),
])
def test_dynamic_factor_names_subtract_the_active_base(base_loader, expected):
    raw = pd.DataFrame({("feature", name): [0.0] for name in ("dynamic", "OPEN0", "ROC5")})
    static = StaticDataLoader(raw)
    loader = SimpleNamespace(data_loader_l=[base_loader, static]) if base_loader else static
    assert multi._dynamic_factor_names(loader, raw) == expected


def test_dynamic_factor_diagnostics_use_raw_coverage_fractional_ties_and_positional_importance():
    date = pd.Timestamp("2026-09-10")
    index = pd.MultiIndex.from_product([[date, date + pd.Timedelta(days=1)], range(24)],
                                       names=["datetime", "instrument"])
    data = [0, 1, 1, 1, *range(4, 22), np.nan, np.inf]
    raw = pd.DataFrame({("feature", "risk"): 1., ("feature", "dynamic"): data + [999] * 24,
                        ("feature", "OPEN0"): 0.}, index=index)
    labels = pd.Series(np.arange(24) / 10_000, index=index[:24])
    residuals = -labels
    columns = raw["feature"].columns
    importances = []
    for gain, split in [([0, 2, 8], [0, 4, 6]), ([2, 6, 2], [2, 8, 0])]:
        booster = Mock()
        booster.feature_name.return_value = ["Column_0", "Column_1", "Column_2"]
        booster.feature_importance.side_effect = lambda importance_type: {"gain": gain, "split": split}[importance_type]
        importances.append(lgbm.feature_importance(SimpleNamespace(model=booster), columns))
        booster.feature_name.assert_not_called()
    diagnostics = multi._factor_diagnostics(raw, ["dynamic"], labels, residuals, importances)
    dynamic = diagnostics["dynamic"]
    assert dynamic["finite_fraction"] == pytest.approx(22 / 24)
    assert dynamic["nonzero_finite_fraction"] == pytest.approx(21 / 24)
    assert dynamic["standalone_resid_rank_ic"] == pytest.approx(-0.9988700550129496)
    assert dynamic["standalone_top20_excess_bps"] == pytest.approx(-0.05)
    assert dynamic["standalone_bot20_excess_bps"] == pytest.approx(-2.0)
    assert dynamic["lgbm_gain_share"] == pytest.approx(.4)
    assert dynamic["lgbm_split_share"] == pytest.approx(.6)
    assert dynamic["lgbm_gain_rank"] == 2
    json.dumps(diagnostics, allow_nan=False)


def _candidate(rank_ic, rank_icir=1., **kwargs):
    return {"rank_ic_mean": rank_ic, "rank_icir": rank_icir, "coverage": .9,
            "nan_ratio": .1, "labeled_days": 30, **kwargs}


def test_round_selection_smooths_gates_and_breaks_ties_by_secondary_and_upper_median():
    options = lgbm.TwoStageConfig()
    plateau = [(45, _candidate(1.)), *((i, _candidate(.3)) for i in (50, 55, 60, 65))]
    assert lgbm._select_rounds(plateau, options) == 60
    assert lgbm._select_rounds(plateau[:1], options) is None
    peak = [(i, _candidate(value)) for i, value in zip((50, 55, 60, 65, 70), (.4, .01, .5, .01, .4))]
    assert lgbm._select_rounds(peak, replace(options, smoothing_window=1)) == 60
    assert lgbm._select_rounds(peak, options) == 65
    assert lgbm._select_rounds([(50, _candidate(.3, 2)), (55, _candidate(.3005, 1))], options) == 50
    assert lgbm._select_rounds([(50, _candidate(.3, -1))], options) is None
    assert lgbm._select_rounds([(50, _candidate(-.3))], options) is None
    for gate, value in [("coverage", .7), ("nan_ratio", .3), ("labeled_days", 19)]:
        assert lgbm._select_rounds([(50, _candidate(.3) | {gate: value})], options) is None


def _lgbm_data(*, degenerate=False, missing_validation=False):
    dates = pd.bdate_range("2026-01-05", periods=7)
    index = pd.MultiIndex.from_product([dates, range(36)], names=["datetime", "instrument"])
    signal = np.tile(np.linspace(-1, 1, 36), len(dates))
    labels = signal.copy()
    if degenerate:
        labels[3 * 36:6 * 36] = 0.8
    if missing_validation:
        labels[3 * 36:6 * 36] = np.nan
    raw = pd.DataFrame({("feature", "signal"): signal, ("label", "LABEL0"): labels}, index=index)
    fold = {"train": ["2026-01-05", "2026-01-07"], "valid": ["2026-01-08", "2026-01-12"],
            "test": ["2026-01-13", "2026-01-13"]}
    config = {"class": "DatasetH", "kwargs": {"handler": {"kwargs": {"learn_processors": ["DropnaLabel"]}}}}
    return multi._fold_dataset(config, raw, fold)


def test_tabular_fold_trims_only_rows_before_train_and_ts_keeps_lookback():
    dates = pd.bdate_range("2026-01-05", periods=6)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    raw = pd.DataFrame({("feature", "signal"): np.arange(len(index)), ("label", "LABEL0"): 1.0}, index=index)
    fold = {
        "train": [str(dates[2].date()), str(dates[3].date())],
        "test": [str(dates[4].date())] * 2,
    }
    config = {"class": DatasetH, "kwargs": {"handler": {"kwargs": {"infer_processors": [Float64Features()]}}}}

    tabular = multi._fold_dataset(config, raw, fold)
    sampler = multi._fold_dataset(
        {"class": TSDatasetH, "kwargs": config["kwargs"] | {"step_len": 3}}, raw, fold
    )

    trimmed = tabular.handler.fetch(col_set=DataHandlerLP.CS_RAW, data_key=DataHandlerLP.DK_R)
    pd.testing.assert_frame_equal(trimmed, raw.loc[dates[2]:dates[4]])
    np.testing.assert_array_equal(sampler.prepare("train", col_set="feature")[0], [[0.], [2.], [4.]])
    assert raw[("feature", "signal")].dtype == np.int64

    class Cumulative(Processor):
        def __call__(self, frame):
            frame[("feature", "signal")] = frame[("feature", "signal")].groupby(level="instrument").cumsum()
            return frame

    config["kwargs"]["handler"]["kwargs"]["infer_processors"].append(Cumulative())
    custom = multi._fold_dataset(config, raw, fold)
    assert custom.prepare("train", col_set="feature").iloc[0, 0] == 6.


def test_fold_liquidity_cache_preserves_normalized_exposures_and_multiple_processors(monkeypatch):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-01-05", periods=8)
    index = pd.MultiIndex.from_product([dates, range(18)], names=["datetime", "instrument"])
    risk = rng.normal(size=len(index)) + np.repeat([0, 0, 0, 0, 0, 12, 4, 4], 18)
    labels = rng.normal(size=len(index)) + risk
    labels[[1, 50, 84]] = np.nan
    risk[100] = np.nan
    raw = pd.DataFrame({("feature", "risk"): risk.astype("float32"), ("label", "LABEL0"): labels}, index=index)
    expr = DEFAULT_LIQUIDITY_EXPRESSION
    liquidity = pd.DataFrame({expr: rng.normal(size=len(index))}, index=index.swaplevel())

    def features(instruments, fields, *, start_time, end_time):
        inst = liquidity.index.get_level_values("instrument")
        day = liquidity.index.get_level_values("datetime")
        return liquidity.loc[inst.isin(instruments) & (day >= start_time) & (day <= end_time), fields]

    fetch = Mock(side_effect=features)
    monkeypatch.setattr(feature_processors, "D", SimpleNamespace(features=fetch))
    fold = {"train": ["2026-01-07", "2026-01-09"], "valid": ["2026-01-12", "2026-01-12"],
            "test": ["2026-01-13", "2026-01-13"]}
    deploy = {"train": [fold["train"][0], fold["valid"][1]], "test": fold["test"]}
    processor = CSRiskNeutralizeLabel(risk_features=["risk"], min_cross_section=4)
    handler = {
        "infer_processors": [Float64Features(), {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature"}},
                             {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
        "learn_processors": ["DropnaLabel", processor],
    }
    config = {"class": "DatasetH", "kwargs": {"handler": {"kwargs": handler}}}
    expected = [multi._fold_dataset(config, raw, spec) for spec in (fold, deploy)]
    fetch.reset_mock()
    cached_liquidity = feature_processors._load_risk_expressions(raw["label"].dropna().index, [expr])[expr]
    load_liquidity = Mock(return_value=cached_liquidity)
    for spec, native in zip((fold, deploy), expected, strict=True):
        cached = multi._fold_dataset(config, raw, spec, load_liquidity=load_liquidity)
        for name in spec:
            for key in (DataHandlerLP.DK_L, DataHandlerLP.DK_I):
                pd.testing.assert_frame_equal(cached.prepare(name, data_key=key), native.prepare(name, data_key=key),
                                              check_exact=True)
    assert fetch.call_count == 1
    assert fetch.call_args.kwargs == {"start_time": dates[0], "end_time": dates[-1]}
    residuals = [data.prepare("test", col_set="label", data_key=DataHandlerLP.DK_L) for data in expected]
    assert not residuals[0].equals(residuals[1])
    precomputed = processor(raw.dropna(subset=[("label", "LABEL0")]))["label"].loc[slice(*fold["test"])]
    assert not residuals[0].equals(precomputed)

    handler["learn_processors"].append(CSRiskNeutralizeLabel(risk_features=[], liquidity_expr=None, clip_std=0.5))
    load_liquidity.reset_mock()
    custom = multi._fold_dataset(config, raw, fold, load_liquidity=load_liquidity)
    load_liquidity.assert_not_called()
    assert custom.prepare("test", col_set="label", data_key=DataHandlerLP.DK_L).abs().max().iloc[0] <= 0.5


@pytest.mark.parametrize("degenerate", [False, True])
def test_native_lightgbm_calibration_patience_and_loss_fallback(monkeypatch, degenerate):
    dataset = _lgbm_data(degenerate=degenerate)
    options = replace(lgbm.TwoStageConfig(), candidate_step=2, rank_ic_min_rounds=4,
                      rank_ic_early_stopping_rounds=4, min_labeled_days=3)
    model = LGBModel(num_boost_round=12, num_threads=1, min_data_in_leaf=5, num_leaves=4)
    if degenerate:
        history = {}
        datasets, names = zip(*model._prepare_data(dataset))
        lgb.train(model.params, datasets[0], num_boost_round=12, valid_sets=list(datasets), valid_names=list(names),
                  callbacks=[lgb.record_evaluation(history)])
        iteration = int(np.argmin(history["valid"]["l2"])) + 1
        assert lgbm.calibrate(model, dataset, options) == (iteration, True)
    else:
        def plateau(self, scores):
            assert np.isfinite(scores).all() and np.ptp(scores) > 0
            return _candidate(.3) | {"labeled_days": 3}

        measured = Mock(side_effect=plateau)
        def measure(self, scores):
            return measured(self, scores)
        monkeypatch.setattr(lgbm.PreparedRankSignalMetrics, "compute", measure)
        assert lgbm.calibrate(model, dataset, options) == (6, False)
        assert measured.call_count == 4  # Rounds 2, 4, 6, 8. Patience starts at round 4.


def test_real_final_refit_uses_selected_rounds_when_validation_has_no_labels(monkeypatch):
    dataset = _lgbm_data(missing_validation=True)
    options = replace(lgbm.TwoStageConfig(), rank_ic_min_rounds=2, candidate_step=2, min_labeled_days=1)
    original = {"class": "LGBModel", "module_path": "qlib.contrib.model.gbdt",
                "kwargs": {"num_iterations": 4, "early_stopping_round": 1, "num_threads": 1, "min_data_in_leaf": 5}}
    dataset.prepare = Mock(wraps=dataset.prepare)
    calibration = multi._seeded_model(original, 42)
    rounds, fallback = lgbm.calibrate(calibration, dataset, options)
    assert rounds == 4 and fallback
    assert dataset.segments["valid"] == ["2026-01-08", "2026-01-12"]
    assert any(call.args == ("valid",) and call.kwargs == {"col_set": "feature", "data_key": DataHandlerLP.DK_I}
               for call in dataset.prepare.call_args_list)
    assert any(call.args == ("valid",) and call.kwargs == {"col_set": "label", "data_key": DataHandlerLP.DK_L}
               for call in dataset.prepare.call_args_list)

    raw = dataset.handler.fetch(col_set=DataHandlerLP.CS_RAW, data_key=DataHandlerLP.DK_R)
    config = {"class": "DatasetH", "kwargs": {"handler": {"kwargs": {"learn_processors": ["DropnaLabel"]}}}}
    deploy = multi._fold_dataset(config, raw, {"train": ["2026-01-05", "2026-01-12"], "test": dataset.segments["test"]})
    deployed = multi._seeded_model(lgbm.final_refit_config(original, rounds), 42)
    monkeypatch.setattr(multi.R, "log_metrics", Mock())
    deployed.fit(deploy, num_boost_round=rounds, early_stopping_rounds=0)
    assert deployed.model.current_iteration() == rounds
    assert deployed.model.feature_name() == ["Column_0"]
    importance = lgbm.feature_importance(deployed, deploy.prepare("train", col_set="feature").columns)
    assert importance.loc["signal"].to_dict() == {"gain": 1., "split": 1.}
    prediction = deployed.predict(deploy)
    assert len(prediction) == 36 and prediction.index.get_level_values("datetime").unique().tolist() == [
        pd.Timestamp("2026-01-13")
    ]


def test_prepared_rank_metrics_match_daily_spearman_with_missing_scores():
    dataset = _lgbm_data()
    feature = dataset.prepare("valid", col_set="feature", data_key=DataHandlerLP.DK_I).iloc[:, 0]
    labels = dataset.prepare("valid", col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0]
    scores = feature.copy()
    scores.loc[scores.index.get_level_values("datetime") == "2026-01-09"] *= -1
    scores.iloc[[0, 2, 4]] = np.nan
    _, expected_ic = calc_ic(scores, labels)
    metrics = lgbm.PreparedRankSignalMetrics(labels, scores.index, lgbm.TwoStageConfig()).compute(scores.to_numpy())
    assert metrics["rank_ic_mean"] == pytest.approx(expected_ic.mean())
    assert metrics["rank_icir"] == pytest.approx(expected_ic.mean() / expected_ic.std())
    assert metrics["coverage"] == pytest.approx(105 / 108)
    assert metrics["nan_ratio"] == pytest.approx(3 / 108)
    assert metrics["labeled_days"] == 3


@pytest.mark.parametrize("monitor,secondary", [
    ("rank_ic_mean", "rank_icir"),
    ("top_bottom_spread", "rank_icir"),
    ("rank_ic_mean", "top_bottom_spread"),
])
def test_prepared_rank_metrics_preserve_ties_exact_zero_and_spread(monkeypatch, monitor, secondary):
    days = pd.date_range("2026-01-05", periods=6)
    index = pd.MultiIndex.from_product([days, range(6)], names=["datetime", "instrument"])
    labels = pd.Series([
        0, 1, 2, 3, np.nan, np.nan, 1, 2, 2, 7, 7, 7, 0, 1, 1, 2, 2, 3,
        4, 4, 4, 4, 4, 4, -1, 0, 0, 1, 1, 2, -1, 0, 0, 1, 1, 2,
    ], index=index)
    scores = np.array([
        0, 1, 1, 0, 9, 9, 4, np.nan, 3, 3, 1, 1, 0, 1, 1, 2, 2, np.inf,
        0, 8, 8, 2, 2, 2, 3, 3, 3, 3, 3, 3, np.nan, np.nan, 2, 1, np.nan, np.nan,
    ])
    daily, spreads = [], []
    for values, targets in zip(scores.reshape(-1, 6), labels.to_numpy().reshape(-1, 6), strict=True):
        present = ~np.isnan(values) & ~np.isnan(targets)
        values, targets = values[present], targets[present]
        if len(values) < 3:
            continue
        ranks = np.column_stack((rankdata(values), rankdata(targets)))
        if (np.ptp(ranks, axis=0) > 0).all():
            daily.append(np.corrcoef(ranks, rowvar=False)[0, 1])
        order = pd.Series(values).sort_values(ascending=False).index.to_numpy()
        spreads.append(targets[order[0]] - targets[order[-1]])
    daily = pd.Series(daily)
    options = replace(lgbm.TwoStageConfig(), monitor=monitor, secondary_monitor=secondary, min_cross_section=3)
    evaluator = lgbm.PreparedRankSignalMetrics(labels, index, options)
    sort = pd.Series.sort_values
    calls = []

    def sort_values(self, *args, **kwargs):
        calls.append(len(self))
        return sort(self, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "sort_values", sort_values)
    metrics = evaluator.compute(scores)
    assert daily.iloc[0] == 0.0
    assert metrics["rank_ic_mean"] == daily.mean()
    assert metrics["rank_icir"] == daily.mean() / daily.std()
    assert metrics["rank_ic_positive_ratio"] == (daily > 0).mean()
    assert metrics["labeled_days"] == 3
    assert metrics["observation_count"] == 29
    assert metrics["avg_cross_section_count"] == 27 / 5
    if "top_bottom_spread" in (monitor, secondary):
        assert len(calls) == len(spreads)
        assert metrics["top_bottom_spread"] == np.mean(spreads)
    else:
        assert not calls and "top_bottom_spread" not in metrics


def test_calibration_reuses_arrays_and_keeps_seed_specific_binning_and_validation(monkeypatch):
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2026-01-05", periods=4)
    index = pd.MultiIndex.from_product([dates, range(500)], names=["datetime", "instrument"])
    x = rng.normal(size=(len(index), 3))
    raw = pd.DataFrame(np.column_stack((x, 2 * x[:, 0] + x[:, 1] + rng.normal(size=len(index)))),
                       index=index, columns=pd.MultiIndex.from_tuples([
                           ("feature", "x"), ("feature", "y"), ("feature", "z"), ("label", "LABEL0"),
                       ]))
    fold = {"train": ["2026-01-05", "2026-01-06"], "valid": ["2026-01-07", "2026-01-07"],
            "test": ["2026-01-08", "2026-01-08"]}
    config = {"class": "DatasetH", "kwargs": {"handler": {"kwargs": {}}}}
    dataset = multi._fold_dataset(config, raw, fold)
    model_config = {"class": "LGBModel", "module_path": "qlib.contrib.model.gbdt", "kwargs": {
        "num_threads": 1, "num_boost_round": 12, "min_data_in_leaf": 5, "deterministic": True,
        "subsample_for_bin": 120, "objective": "huber",
    }}
    models = [multi._seeded_model(model_config, seed) for seed in (42, 123)]
    original_train = lgb.train
    references = []
    for model in models:
        datasets, names = zip(*model._prepare_data(dataset))
        history = {}
        booster = original_train(model.params, datasets[0], num_boost_round=model.num_boost_round,
                                 valid_sets=list(datasets), valid_names=list(names),
                                 keep_training_booster=True, callbacks=[lgb.record_evaluation(history)])
        references.append((booster, history["valid"]["huber"]))
    assert references[0][0].dump_model()["tree_info"] != references[1][0].dump_model()["tree_info"]

    dataset.prepare = Mock(wraps=dataset.prepare)
    options = replace(lgbm.TwoStageConfig(), rank_ic_min_rounds=100)
    prepared = lgbm.prepare_calibration(models[0], dataset, options)
    assert dataset.prepare.call_count == 4
    instances = []

    def train(params, train_set, *, callbacks, valid_sets, valid_names, **kwargs):
        assert valid_names == ["valid"] and len(valid_sets) == 1
        assert not any(train_set is previous for previous in instances) and train_set.data is prepared.arrays[0][0]
        history = {}
        result = original_train(params, train_set, callbacks=[*callbacks, lgb.record_evaluation(history)],
                                valid_sets=valid_sets, valid_names=valid_names, **kwargs)
        reference, loss = references[len(instances)]
        assert history == {"valid": {"huber": loss}}
        assert result.dump_model()["tree_info"] == reference.dump_model()["tree_info"]
        np.testing.assert_array_equal(result.predict(x), reference.predict(x))
        instances.append(train_set)
        return result

    monkeypatch.setattr(lgb, "train", train)
    for model, (_, loss) in zip(models, references, strict=True):
        assert lgbm.calibrate(model, dataset, options, prepared=prepared) == (int(np.argmin(loss)) + 1, True)
    assert dataset.prepare.call_count == 4


def test_prefix_predictions_match_native_and_reuse_trees():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(64, 4))
    train = lgb.Dataset(features, label=features[:, 1])
    booster = lgb.train({"objective": "regression", "min_data_in_leaf": 5, "num_threads": 1, "verbosity": -1},
                        train, num_boost_round=10)
    predictor = lgbm.PrefixPredictor(features, {"num_threads": 1}, check_interval=4)
    native_predict = booster.predict
    spy = Mock(wraps=native_predict)
    booster.predict = spy
    iterations = (2, 4, 6, 9)
    for iteration in iterations:
        scores = predictor.predict(booster, iteration, verify=iteration == 9)
        np.testing.assert_array_equal(scores, native_predict(features, num_iteration=iteration, num_threads=1))
    np.testing.assert_array_equal(predictor.predict(booster, 9, verify=True), scores)
    leaf_calls = [call.kwargs for call in spy.call_args_list if call.kwargs.get("pred_leaf")]
    assert [(call["start_iteration"], call["num_iteration"]) for call in leaf_calls] == [(0, 2), (2, 2), (4, 2), (6, 3)]
    assert [call.kwargs["num_iteration"] for call in spy.call_args_list if not call.kwargs.get("pred_leaf")] == [2, 6, 9]


@pytest.mark.parametrize("late_mismatch", [False, True])
def test_prefix_mismatch_automatically_falls_back_to_native_calibration(monkeypatch, late_mismatch):
    dataset = _lgbm_data(degenerate=True)
    model = LGBModel(num_boost_round=8, num_threads=1, min_data_in_leaf=5)
    options = replace(lgbm.TwoStageConfig(), candidate_step=2, rank_ic_min_rounds=2, min_labeled_days=1)
    original = lgbm._calibration_candidates
    native = original(model, dataset, dataset.prepare("valid", col_set="feature").to_numpy(),
                      lgbm.PreparedRankSignalMetrics(
                          dataset.prepare("valid", col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0],
                          dataset.prepare("valid", col_set="feature").index, options),
                      options, None, use_prefix=False)[1]
    original_leaf_values = lgbm._leaf_values
    calls = 0

    def wrong_leaf_values(tree):
        nonlocal calls
        calls += 1
        values = original_leaf_values(tree)
        return values + 1 if calls >= (3 if late_mismatch else 1) else values

    monkeypatch.setattr(lgbm, "_leaf_values", wrong_leaf_values)
    spy = Mock(wraps=original)
    monkeypatch.setattr(lgbm, "_calibration_candidates", spy)
    assert lgbm.calibrate(model, dataset, options) == (native, True)
    assert [call.kwargs["use_prefix"] for call in spy.call_args_list] == ([True, False] if late_mismatch else [True])


@pytest.mark.parametrize("hold_days", [[], [0], [-5], [5, 5], [5.0], [True], "5"])
def test_invalid_eval_hold_days(hold_days):
    with pytest.raises(ValueError, match="eval_hold_days"):
        multi._parse_eval_hold_days({"eval_hold_days": hold_days})


@pytest.mark.parametrize("ref", ["bad", {"topk": 0, "n_drop": 2}, {"topk": 20, "n_drop": -1}, {"topk": True}])
def test_invalid_topk_dropout_reference(ref):
    with pytest.raises(ValueError, match="topk_dropout_reference"):
        multi._parse_topk_dropout_reference({"topk_dropout_reference": ref})


def test_overlapping_portfolio_grid_and_topk_dropout_reference(monkeypatch):
    dates = pd.date_range("2026-01-05", periods=4)
    primary_rep = pd.DataFrame({"return": [0.02, 0.01, 0.015, 0.005], "bench": 0.005, "cost": 0.001}, index=dates)
    alt_reps = {
        ("OverlappingTopkStrategy", 20, 10): pd.DataFrame({"return": [0.018, 0.012, 0.014, 0.006], "bench": 0.005, "cost": 0.0005}, index=dates),
        ("OverlappingTopkStrategy", 30, 5): pd.DataFrame({"return": [0.016, 0.011, 0.013, 0.007], "bench": 0.005, "cost": 0.001}, index=dates),
        ("OverlappingTopkStrategy", 30, 10): pd.DataFrame({"return": [0.015, 0.010, 0.012, 0.008], "bench": 0.005, "cost": 0.0005}, index=dates),
        ("HistoricalTopkDropoutStrategy", 20, None): pd.DataFrame({"return": [0.025, -0.005, 0.010, 0.005], "bench": 0.005, "cost": 0.001}, index=dates),
    }
    calls = []

    def fake_backtest(*, strategy, executor, **backtest_kwargs):
        cls = strategy["class"]
        k = strategy["kwargs"]["topk"]
        h = strategy["kwargs"].get("hold_days")
        calls.append((cls, k, h))
        return {"1day": (alt_reps[(cls, k, h)], None)}, None

    monkeypatch.setattr(multi, "backtest", fake_backtest)
    record = SimpleNamespace(
        strategy_config={
            "class": "OverlappingTopkStrategy",
            "module_path": "rdagent.scenarios.qlib.experiment.overlapping_strategy",
            "kwargs": {"topk": 20, "hold_days": 5, "forbid_all_trade_at_limit": False},
        },
        executor_config={"class": "SimulatorExecutor", "kwargs": {"time_per_step": "day"}},
        backtest_config={"start_time": "2026-01-05", "end_time": "2026-01-08"},
    )
    scores = pd.DataFrame({"score": [1.0]})
    grid, by_k = multi._overlapping_portfolio_grid(record, [20, 30], [5, 10], scores, primary_rep)
    assert set(grid.keys()) == {"k20_h5", "k20_h10", "k30_h5", "k30_h10"}
    assert calls == [
        ("OverlappingTopkStrategy", 20, 10),
        ("OverlappingTopkStrategy", 30, 5),
        ("OverlappingTopkStrategy", 30, 10),
    ]
    assert grid["k20_h5"] == multi._portfolio_metrics(primary_rep)
    assert by_k == {"20": grid["k20_h5"], "30": grid["k30_h5"]}
    mean_metrics = multi._mean_portfolio_metrics(list(grid.values()))
    assert mean_metrics["information_ratio_with_cost"] == pytest.approx(
        np.mean([v["information_ratio_with_cost"] for v in grid.values()])
    )
    ref = multi._topk_dropout_reference(record, {"topk": 20, "n_drop": 2}, scores)
    assert ref == multi._portfolio_metrics(alt_reps[("HistoricalTopkDropoutStrategy", 20, None)])

