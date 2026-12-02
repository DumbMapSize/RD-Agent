import json
import random
import re
from copy import deepcopy
from datetime import date
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow.tracking import MlflowClient
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.data.dataset import TSDatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import RobustZScoreNorm
from qlib.workflow import record_temp
from qlib.workflow.recorder import MLflowRecorder

from rdagent.scenarios.qlib.developer.feedback import _comparison_evidence, _experiment_evidence
from rdagent.scenarios.qlib.experiment import multi_fold_eval as multi
from rdagent.scenarios.qlib.experiment import workspace
from rdagent.utils.env import EnvResult

FOLDS = [
    {"name": "first", "train": ["2026-01-05", "2026-01-06"], "valid": ["2026-01-07", "2026-01-07"],
     "test": ["2026-01-08", "2026-01-09"]},
    {"name": "second", "train": ["2026-01-05", "2026-01-07"], "valid": ["2026-01-08", "2026-01-09"],
     "test": ["2026-01-12", "2026-01-13"]},
]
R3 = [
    ("F1_2022_2023", ["2018-02-22", "2021-02-19"], ["2021-02-24", "2022-02-24"], ["2022-03-01", "2023-08-31"]),
    ("F2_2023_2025", ["2019-08-26", "2022-08-24"], ["2022-08-29", "2023-08-29"], ["2023-09-01", "2025-02-27"]),
    ("F3_2025_2026", ["2021-02-22", "2024-02-21"], ["2024-02-26", "2025-02-25"], ["2025-02-28", "2026-09-10"]),
]
TEMPLATE_DIR = Path(multi.__file__).parent
TEMPLATES = sorted(TEMPLATE_DIR.glob("*_template/conf*.yaml"))


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.name)
def test_templates_use_fixed_schedule(path):
    config = yaml.safe_load(multi.render_template(str(path)))
    folds, seeds = multi._parse_multi_fold(config["multi_fold"])
    assert [(f["name"], f["train"], f["valid"], f["test"]) for f in folds] == R3
    assert seeds == ([42, 123, 2024] if config["task"]["model"]["class"] == "LGBModel" else [42])
    if config["task"]["model"]["class"] == "LGBModel":
        assert config["task"]["model"]["kwargs"]["deterministic"] is True
    assert config["multi_fold"]["blend"] == "rank_avg"
    assert config["port_analysis_config"]["backtest"]["start_time"] == date(2022, 3, 2)
    assert config["port_analysis_config"]["backtest"]["end_time"] == date(2026, 9, 11)
    handler = config["data_handler_config"]
    assert (str(handler["start_time"]), str(handler["end_time"])) == ("2017-09-04", "2026-09-14")
    assert {
        name: list(map(str, bounds)) for name, bounds in config["task"]["dataset"]["kwargs"]["segments"].items()
    } == {key: folds[-1][key] for key in ("train", "valid", "test")}
    norm = handler["infer_processors"][1]["kwargs"]
    assert [str(norm["fit_start_time"]), str(norm["fit_end_time"])] == folds[-1]["train"]
    prompts = yaml.safe_load((TEMPLATE_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    for key in ("qlib_factor_experiment_setting", "qlib_model_experiment_setting"):
        setting = prompts[key]
        assert re.findall(r"\d{4}-\d{2}-\d{2}", setting) == [day for fold in folds for day in fold["test"]]
        for fold in folds:
            assert f"{fold['name'].split('_')[0]}: {'..'.join(fold['test'])}" in setting
        assert "R3" in setting and "3-year rolling train + 1-year validation" in setting
        assert (f"{len(seeds)}-seed rank average" if len(seeds) > 1 else f"({len(seeds)} seed)") in setting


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
    ("multi_fold: {}\ntask: {}", False),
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


@pytest.mark.parametrize(("dataset_type", "seeds", "invalid_seed", "invalid_mode"), [
    ("DatasetH", [42, 123], None, None),
    ("TSDatasetH", [42], None, None),
    ("DatasetH", [42, 123], 123, "all_nan"),
    ("DatasetH", [42, 123], 123, "pos_inf"),
    ("DatasetH", [42, 123], 123, "neg_inf"),
])
def test_multi_fold_evaluation(tmp_path, monkeypatch, capsys, dataset_type, seeds, invalid_seed, invalid_mode):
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
    monkeypatch.setattr(multi, "TestLoader", lambda: SimpleNamespace(load=load), raising=False)

    fits = []
    original_fit = RobustZScoreNorm.fit

    def fit_normalizer(self, frame):
        fits.append((str(self.fit_start_time), str(self.fit_end_time), frame.index.get_level_values("datetime").max()))
        original_fit(self, frame)

    monkeypatch.setattr(RobustZScoreNorm, "fit", fit_normalizer)
    models, calls, residuals = [], [], []

    class TestModel:
        def fit(self, dataset):
            fold = next(fold["name"] for fold in FOLDS if fold["test"] == dataset.segments["test"])
            marker = f"Multi-fold run: fold={fold}; seed={self.seed}"
            assert re.search(
                rf" INFO - qlib\.multi_fold_eval - \[multi_fold_eval\.py:\d+\] - {re.escape(marker)}$",
                capsys.readouterr().err,
                re.MULTILINE,
            )
            raw_index = dataset.handler.fetch(data_key=DataHandlerLP.DK_R).index
            assert raw_index.get_level_values("datetime").min() == dates[0]
            assert raw_index.get_level_values("datetime").max() == pd.Timestamp(dataset.segments["test"][1])
            if dataset_type == "TSDatasetH":
                assert isinstance(dataset, TSDatasetH)
                assert dataset.step_len == 2 and dates[0] in dataset.cal
                np.testing.assert_array_equal(dataset.prepare("train", col_set="feature")[0].shape, (2, 1))
            test = slice(*dataset.segments["test"])
            residuals.append(dataset.handler.fetch(test, col_set="label", data_key=DataHandlerLP.DK_L).iloc[:, 0])
            calls.append((random.random(), np.random.rand()))

        def predict(self, dataset):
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
                              "kwargs": {"signal": "<PRED>", "topk": 2}},
                 "backtest": {"start_time": str(report.index[0].date()), "end_time": str(report.index[-1].date())},
             }}},
        ],
    }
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
    assert fits == [(*fold["train"], pd.Timestamp(fold["test"][1])) for fold in FOLDS]
    expected_kwargs = []
    for seed in seeds * len(FOLDS):
        kwargs = {"n_estimators": 10, "seed": seed}
        if dataset_type == "DatasetH":
            kwargs.update(feature_fraction_seed=seed, bagging_seed=seed, data_random_seed=seed)
        expected_kwargs.append(kwargs)
    assert models == expected_kwargs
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
