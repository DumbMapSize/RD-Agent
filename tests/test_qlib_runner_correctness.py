import json
import pickle
import struct
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from rdagent.components.coder.CoSTEER.evaluators import CoSTEERMultiFeedback
from rdagent.components.coder.factor_coder.factor import FactorTask
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.exception import FactorEmptyError
from rdagent.core.proposal import HypothesisFeedback, Trace
from rdagent.scenarios.qlib.developer import factor_runner as factor_runner_module
from rdagent.scenarios.qlib.developer import model_runner as model_runner_module
from rdagent.scenarios.qlib.developer.factor_runner import QlibFactorRunner
from rdagent.scenarios.qlib.developer.feedback import _comparison_evidence
from rdagent.scenarios.qlib.developer.model_runner import QlibModelRunner
from rdagent.scenarios.qlib.experiment import factor_experiment as factor_experiment_module
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.experiment.model_experiment import QlibModelExperiment
from rdagent.scenarios.qlib.experiment.quant_experiment import QlibQuantScenario
from rdagent.scenarios.qlib.experiment.workspace import QlibFBWorkspace
from rdagent.scenarios.qlib.proposal.factor_proposal import QlibFactorHypothesis2Experiment
from rdagent.components.coder.model_coder.model import ModelTask


@pytest.fixture(autouse=True)
def no_market_data(monkeypatch):
    monkeypatch.setattr(factor_runner_module, "_alpha158_reference", Mock(return_value=None))


def _factor_frame(name: str, dates: list[str], values: list[float]) -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(dates), ["SH600000"] * len(dates)],
        names=["datetime", "instrument"],
    )
    return pd.DataFrame({name: values}, index=index)


@pytest.fixture
def factor_rounds(monkeypatch, tmp_path):
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    templates = tmp_path / "factor_template"
    copytree(Path(factor_experiment_module.__file__).with_name("factor_template"), templates)
    monkeypatch.setattr(factor_experiment_module, "__file__", str(tmp_path / "factor_experiment.py"))
    provider = tmp_path / "provider"
    dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    symbols = ["SH600000", "SH600001", "SH600002", "SH600003"]
    config_path = templates / "conf_baseline.yaml"
    config_path.write_text(config_path.read_text().replace("~/.qlib/qlib_data/cn_data", str(provider)))

    index = pd.MultiIndex.from_product([dates, symbols], names=["datetime", "instrument"])
    baseline_calls = []
    failures = set()

    def execute(workspace, qlib_config_name, run_env=None):
        path = workspace.workspace_path
        is_baseline = qlib_config_name == "conf_baseline.yaml"
        if is_baseline:
            baseline_calls.append(path)
            if path in failures:
                return None, "synthetic baseline failed"
        artifacts = path / "mlruns/experiment/run/artifacts"
        (artifacts / "portfolio_analysis").mkdir(parents=True)
        report = pd.DataFrame({"return": [0.02, -0.01], "bench": [0.01, 0.0], "cost": 0.001}, index=dates)
        report.to_pickle(path / "ret.pkl")
        report.to_pickle(artifacts / "portfolio_analysis/report_normal_1day.pkl")
        pd.DataFrame({"score": [4.0, 3.0, 2.0, 1.0] * 2}, index=index).to_pickle(artifacts / "pred.pkl")
        pd.DataFrame({"label": [0.4, 0.2, -0.2, -0.4] * 2}, index=index).to_pickle(artifacts / "label.pkl")
        pd.to_pickle({"record": [{"kwargs": {"config": {"strategy": {
            "class": "TopkDropoutStrategy", "kwargs": {"topk": 20},
        }}}}]}, artifacts / "task")
        (artifacts / "multi_fold_summary.json").write_text(json.dumps({
            "folds": [{"name": "F1"}], "overall": {"rank_ic": 0.2}, "per_fold": {"F1": {"test_dates": 2}},
        }))
        return pd.Series({"IC": 0.01 if is_baseline else 0.02}), qlib_config_name

    def factor_data(experiments, **kwargs):
        experiments = experiments if isinstance(experiments, list) else [experiments]
        return pd.DataFrame({
            task.factor_name: ([1.0, 2.0, 3.0, 4.0] if task.factor_name == "second" else [2.0, 4.0, 1.0, 3.0]) * 2
            for exp in experiments for task in exp.sub_tasks
        }, index=index)

    monkeypatch.setattr(QlibFBWorkspace, "execute", execute)
    monkeypatch.setattr(factor_runner_module, "process_factor_data", factor_data)
    trace = Trace(SimpleNamespace())
    converter = QlibFactorHypothesis2Experiment()

    def propose(name, history=trace):
        response = json.dumps({name: {"description": name, "formulation": name, "variables": {}}})
        return converter.convert_response(response, hypothesis=SimpleNamespace(), trace=history)

    return SimpleNamespace(
        trace=trace, propose=propose, runner=QlibFactorRunner(trace.scen), baseline_calls=baseline_calls,
        failures=failures, config_path=config_path, templates=templates, provider=provider,
    )


def _factor_feedback(decision):
    return HypothesisFeedback("", "", "", "", decision=decision)


def test_factor_rounds_reuse_empty_baseline_and_keep_accepted_sota(factor_rounds):
    rounds = factor_rounds
    first = rounds.runner.develop(rounds.propose("first"))
    baseline = first.based_experiments[0]
    workspace = baseline.experiment_workspace.workspace_path
    assert baseline.stdout == "conf_baseline.yaml"
    saved_baseline = pickle.dumps(baseline)
    rounds.trace.hist.append((first, _factor_feedback(False)))

    second = rounds.runner.develop(rounds.propose("second"))
    assert second.based_experiments == [baseline]
    assert rounds.baseline_calls == [workspace]
    comparison = json.loads(_comparison_evidence(second, second.based_experiments[-1]).rsplit("\n", 1)[-1])
    assert comparison["Aligned_samples"] == dict.fromkeys(
        ("benchmark_and_dates", "prediction_index", "labels", "topk", "multi_fold_spec"), True,
    )
    for side in ("Current", "SOTA"):
        assert all(isinstance(comparison[side][key], dict) for key in ("portfolio", "prediction", "topk_labels", "multi_fold"))
    assert rounds.propose("unrelated", Trace(rounds.trace.scen)).based_experiments[0] is not baseline
    rounds.trace.hist.append((second, _factor_feedback(False)))

    resumed = pickle.loads(pickle.dumps(rounds.trace))
    first, second = [exp for exp, _ in resumed.hist]
    baseline = first.based_experiments[0]
    assert second.based_experiments[0] is baseline
    third = rounds.propose("third", resumed)
    assert third.based_experiments == [baseline]
    # Once a factor is promoted, the next round compares against it.
    resumed.hist[-1] = second, _factor_feedback(True)
    third = rounds.runner.develop(rounds.propose("third", resumed))
    assert third.based_experiments == [baseline, second]
    assert rounds.baseline_calls == [workspace]
    assert pickle.dumps(baseline) == saved_baseline


def test_quant_accepted_sota_needs_no_unused_replacement_baseline(factor_rounds):
    rounds = factor_rounds
    trace = Trace(object.__new__(QlibQuantScenario))
    first = rounds.runner.develop(rounds.propose("first", trace))
    trace.hist.append((first, _factor_feedback(True)))
    rounds.config_path.write_text(rounds.config_path.read_text() + "\n# changed template\n")
    before = set(RD_AGENT_SETTINGS.workspace_path.iterdir())
    second = rounds.propose("second", trace)
    assert second.based_experiments == [first]
    assert set(RD_AGENT_SETTINGS.workspace_path.iterdir()) - before == {second.experiment_workspace.workspace_path}
    rounds.runner.develop(second)
    assert len(rounds.baseline_calls) == 1
    frame = pd.read_parquet(second.experiment_workspace.workspace_path / "combined_factors_df.parquet")
    assert list(frame.columns.get_level_values(1)) == ["first", "second"]


def test_factor_rounds_reuse_baseline_after_daily_provider_append(factor_rounds):
    rounds = factor_rounds
    calendar = rounds.provider / "calendars/day.txt"
    instruments = rounds.provider / "instruments/csi300.txt"
    calendar.parent.mkdir(parents=True)
    instruments.parent.mkdir()
    calendar.write_text("2026-09-14\n")
    instruments.write_text("SH600000\t2026-09-14\t2026-09-14\n")
    closes = [rounds.provider / "features" / code / "close.day.bin" for code in ("sh600000", "sh000300")]
    for close in closes:
        close.parent.mkdir(parents=True)
        close.write_bytes(struct.pack("<ff", 0, 10))
    first = rounds.runner.develop(rounds.propose("first"))
    baseline = first.based_experiments[0]
    rounds.trace.hist.append((first, _factor_feedback(False)))

    with calendar.open("a") as stream:
        stream.write("2026-09-15\n")
    instruments.write_text("SH600000\t2026-09-14\t2026-09-15\n")
    for close in closes:
        with close.open("ab") as stream:
            stream.write(struct.pack("<f", 11))

    second = rounds.runner.develop(rounds.propose("second"))
    assert second.based_experiments[0] is baseline
    assert rounds.baseline_calls == [baseline.experiment_workspace.workspace_path]


@pytest.mark.parametrize("change", [
    "config", "support_template",
    "missing_ret", "corrupt_ret", "missing_report", "corrupt_report", "duplicate_report",
    "missing_prediction", "missing_summary", "corrupt_summary", "failed_baseline",
])
def test_factor_rounds_rerun_baseline_when_reuse_checks_fail(factor_rounds, change):
    rounds = factor_rounds
    first = rounds.propose("first")
    baseline = first.based_experiments[0]
    path = baseline.experiment_workspace.workspace_path
    artifacts = path / "mlruns/experiment/run/artifacts"
    report = artifacts / "portfolio_analysis/report_normal_1day.pkl"
    if change == "failed_baseline":
        rounds.failures.add(path)
        with pytest.raises(FactorEmptyError, match="synthetic baseline failed"):
            rounds.runner.develop(first)
        assert baseline.result is None
    else:
        rounds.runner.develop(first)
        assert baseline.result is not None
    rounds.trace.hist.append((first, _factor_feedback(False)))

    if change == "config":
        rounds.config_path.write_text(rounds.config_path.read_text().replace("max_depth: 5", "max_depth: 4"))
    elif change == "support_template":
        with (rounds.templates / "qlib_static_safe_loader.py").open("a") as stream:
            stream.write("\n# revised loader\n")
    elif change == "missing_ret":
        (path / "ret.pkl").unlink()
    elif change == "corrupt_ret":
        (path / "ret.pkl").write_bytes(b"bad pickle")
    elif change == "missing_report":
        report.unlink()
    elif change == "corrupt_report":
        report.write_bytes(b"bad pickle")
    elif change == "duplicate_report":
        copytree(artifacts, path / "mlruns/experiment/other/artifacts")
    elif change == "missing_prediction":
        (artifacts / "pred.pkl").unlink()
    elif change == "missing_summary":
        (artifacts / "multi_fold_summary.json").unlink()
    elif change == "corrupt_summary":
        (artifacts / "multi_fold_summary.json").write_text('{"folds": []}')

    second = rounds.runner.develop(rounds.propose("second"))
    replacement = second.based_experiments[0]
    assert replacement is not baseline
    assert replacement.result is not None
    assert rounds.baseline_calls == [path, replacement.experiment_workspace.workspace_path]


def test_factor_runner_preserves_sota_rows_when_new_factor_is_sparse(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    baseline = QlibFactorExperiment(sub_tasks=[])
    accepted = QlibFactorExperiment(sub_tasks=[FactorTask("sota", "sota", "sota", variables={})])
    candidate = QlibFactorExperiment(sub_tasks=[], based_experiments=[baseline, accepted])
    baseline.result = pd.Series({"IC": 0.01})
    accepted.result = pd.Series({"IC": 0.02})
    candidate.base_features = {}

    sota = _factor_frame("sota", ["2026-01-05", "2026-01-06", "2026-01-07"], [1.0, 2.0, 3.0])
    new = _factor_frame("new", ["2026-01-06", "2026-01-07"], [4.0, 5.0])

    monkeypatch.setattr(RD_AGENT_SETTINGS, "cache_with_pickle", False)
    monkeypatch.setattr(
        factor_runner_module,
        "process_factor_data",
        lambda value, **kwargs: new if value is candidate else sota,
    )
    runner = QlibFactorRunner(SimpleNamespace())
    candidate.experiment_workspace.execute = Mock(return_value=(pd.Series({"IC": 0.03}), "ok"))

    runner.develop(candidate)

    combined = pd.read_parquet(candidate.experiment_workspace.workspace_path / "combined_factors_df.parquet")
    assert combined.index.equals(sota.index)
    assert combined[("feature", "sota")].tolist() == [1.0, 2.0, 3.0]
    assert pd.isna(combined.loc[(pd.Timestamp("2026-01-05"), "SH600000"), ("feature", "new")])


def test_factor_deduplication_keeps_undefined_correlations() -> None:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-05", "2026-01-06"]), ["SH600000", "SH600001", "SH600002"]],
        names=["datetime", "instrument"],
    )
    sota = pd.DataFrame({"sota": [1.0, 2.0, 3.0, 3.0, 2.0, 1.0]}, index=index)
    candidates = pd.DataFrame(
        {
            "duplicate": sota["sota"],
            "undefined": [1.0] * len(index),
        },
        index=index,
    )

    retained = QlibFactorRunner(SimpleNamespace()).deduplicate_new_factors(sota, candidates)

    assert retained.columns.tolist() == ["undefined"]


def test_qlib_runners_do_not_cache_whole_experiment_results() -> None:
    assert not hasattr(QlibFactorRunner.develop, "__wrapped__")
    assert not hasattr(QlibModelRunner.develop, "__wrapped__")


@pytest.mark.parametrize("base_count", [59, 158])
def test_model_runner_sizes_combined_features_from_workspace_loader(monkeypatch, tmp_path, base_count):
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    accepted = QlibFactorExperiment(sub_tasks=[])
    accepted.result = pd.Series({"IC": 0.03})
    task = ModelTask(
        name="model", description="test", architecture="test",
        hyperparameters={}, training_hyperparameters={}, model_type="Tabular",
    )
    candidate = QlibModelExperiment(sub_tasks=[task], based_experiments=[accepted])
    candidate.sub_workspace_list = [SimpleNamespace(file_dict={"model.py": "model code"})]
    workspace = candidate.experiment_workspace
    workspace.execute = Mock(return_value=(pd.Series({"IC": 0.04}), "ok"))
    name = "conf_sota_factors_model.yaml"
    path = workspace.workspace_path / name
    if base_count == 158:
        path.write_text(path.read_text().replace(
            "rdagent.scenarios.qlib.experiment.feature_processors.Alpha158CoreDL", "qlib.contrib.data.loader.Alpha158DL"
        ))
    monkeypatch.setattr(
        model_runner_module, "process_factor_data", lambda _: _factor_frame("accepted", ["2026-01-05"], [1.0]),
    )

    QlibModelRunner(SimpleNamespace()).develop(candidate)

    kwargs = workspace.execute.call_args.kwargs
    assert kwargs["qlib_config_name"] == name
    assert kwargs["run_env"]["num_features"] == str(base_count + 1)


def test_model_runner_forwards_supported_training_hyperparameters() -> None:
    training_hyperparameters = {
        "n_epochs": 7,
        "lr": 0.003,
        "early_stop": 3,
        "batch_size": 128,
        "weight_decay": 0.002,
    }
    experiment_workspace = SimpleNamespace(
        inject_files=Mock(),
        execute=Mock(return_value=(pd.Series({"IC": 0.03}), "training complete")),
    )
    experiment = SimpleNamespace(
        based_experiments=[],
        sub_tasks=[
            SimpleNamespace(
                name="test model",
                model_type="Tabular",
                training_hyperparameters=training_hyperparameters,
            )
        ],
        sub_workspace_list=[SimpleNamespace(file_dict={"model.py": "model code"})],
        experiment_workspace=experiment_workspace,
        result=None,
        stdout="",
    )

    QlibModelRunner(SimpleNamespace()).develop(experiment)

    assert experiment_workspace.inject_files.call_args_list[0].kwargs == {"model.py": "model code"}
    assert set(experiment_workspace.inject_files.call_args_list[1].kwargs) == {"rdagent_general_ptnn.py"}
    experiment_workspace.execute.assert_called_once_with(
        qlib_config_name="conf_baseline_factors_model.yaml",
        run_env={
            "PYTHONPATH": "./",
            "n_epochs": "7",
            "lr": "0.003",
            "early_stop": "3",
            "batch_size": "128",
            "weight_decay": "0.002",
            "optimizer": "adam",
            "optimizer_momentum": "0.0",
            "loss": "mse",
            "huber_delta": "1.0",
            "loss_temperature": "1.0",
            "tail_fraction": "0.2",
            "tail_top_weight": "2.0",
            "tail_bottom_weight": "1.0",
            "ordinal_num_bins": "5",
            "sam_enabled": "false",
            "sam_rho": "0.05",
            "sam_adaptive": "false",
            "batch_mode": "sample",
            "train_shuffle": "true",
            "train_drop_last": "true",
            "checkpoint_metric": "loss",
            "checkpoint_topk": "20",
            "gradient_clip_mode": "value",
            "gradient_clip_threshold": "3.0",
            "scheduler": "plateau",
            "scheduler_factor": "0.5",
            "scheduler_patience": "5",
            "scheduler_min_lr": "1e-06",
            "scheduler_threshold": "1e-05",
            "dataset_cls": "DatasetH",
        },
    )
    assert experiment.result.loc["IC"] == 0.03
    assert experiment.stdout == "training complete"


def test_factor_runner_keeps_only_partially_deduplicated_factor_state(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    baseline = QlibFactorExperiment(sub_tasks=[])
    accepted = QlibFactorExperiment(sub_tasks=[FactorTask("sota", "sota", "sota", variables={})])
    candidate = QlibFactorExperiment(
        sub_tasks=[
            FactorTask("duplicate", "duplicate", "duplicate", variables={}),
            FactorTask("novel", "novel", "novel", variables={}),
        ],
        based_experiments=[baseline, accepted],
    )
    baseline.result = pd.Series({"IC": 0.01})
    accepted.result = pd.Series({"IC": 0.02})
    candidate.base_features = {}
    candidate.sub_workspace_list = [SimpleNamespace(name="duplicate"), SimpleNamespace(name="novel")]
    candidate.prop_dev_feedback = CoSTEERMultiFeedback(
        [SimpleNamespace(name="duplicate"), SimpleNamespace(name="novel")]
    )

    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-01-05", "2026-01-06"]), list("abcd")],
        names=["datetime", "instrument"],
    )
    sota = pd.DataFrame({"sota": [1., 2., 3., 4.] * 2}, index=index)
    new = pd.DataFrame({"duplicate": sota["sota"], "novel": [1., -1., -1., 1.] * 2}, index=index)
    monkeypatch.setattr(
        factor_runner_module,
        "process_factor_data",
        lambda value, **kwargs: new if value is candidate else sota,
    )
    runner = QlibFactorRunner(SimpleNamespace())
    candidate.experiment_workspace.execute = Mock(return_value=(pd.Series({"IC": 0.03}), "ok"))

    runner.develop(candidate)

    assert [task.factor_name for task in candidate.sub_tasks] == ["novel"]
    assert [workspace.name for workspace in candidate.sub_workspace_list] == ["novel"]
    assert [feedback.name for feedback in candidate.prop_dev_feedback] == ["novel"]


@pytest.mark.parametrize("base_count", [59, 158])
def test_factor_runner_reuses_sota_model_training_config_and_adapter(monkeypatch, tmp_path, base_count) -> None:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    accepted_factor = QlibFactorExperiment(sub_tasks=[])
    accepted_factor.result = pd.Series({"IC": 0.02})
    model_task = ModelTask(
        name="time series model",
        description="test",
        architecture="test",
        hyperparameters={},
        training_hyperparameters={
            "optimizer": {"name": "adamw"},
            "loss": {
                "name": "tail_listnet",
                "temperature": 0.8,
                "tail_fraction": 0.15,
                "top_weight": 3.0,
                "bottom_weight": 1.5,
            },
            "sam": {"enabled": True, "rho": 0.04, "adaptive": True},
            "data_loader": {"batch_mode": "date", "shuffle": False, "drop_last": False},
            "checkpoint": {"metric": "rank_ic", "topk": 20},
            "gradient_clip": {"mode": "norm", "threshold": 0.6},
            "scheduler": {"name": "none"},
            "time_series_lookback": 31,
        },
        model_type="TimeSeries",
    )
    accepted_model = QlibModelExperiment(sub_tasks=[model_task])
    accepted_model.result = pd.Series({"IC": 0.03})
    accepted_model.sub_workspace_list = [SimpleNamespace(file_dict={"model.py": "model code"})]
    candidate = QlibFactorExperiment(
        sub_tasks=[FactorTask("new", "new", "new", variables={})],
        based_experiments=[accepted_factor, accepted_model],
    )
    candidate.base_features = {}

    new = _factor_frame("new", ["2026-01-05", "2026-01-06"], [2.0, 1.0])
    monkeypatch.setattr(
        factor_runner_module,
        "process_factor_data",
        lambda value, **kwargs: new,
    )
    runner = QlibFactorRunner(SimpleNamespace())
    candidate.experiment_workspace.inject_files = Mock(wraps=candidate.experiment_workspace.inject_files)
    candidate.experiment_workspace.execute = Mock(return_value=(pd.Series({"IC": 0.04}), "ok"))
    config_name = "conf_combined_factors_sota_model.yaml"
    config_path = candidate.experiment_workspace.workspace_path / config_name
    config_text = config_path.read_text().replace("market: &market csi300", "market: &market csi500")
    if base_count == 158:
        config_text = config_text.replace(
            "rdagent.scenarios.qlib.experiment.feature_processors.Alpha158CoreDL", "qlib.contrib.data.loader.Alpha158DL"
        )
    config_path.write_text(config_text)

    runner.develop(candidate)

    factor_runner_module._alpha158_reference.assert_called_once()
    assert factor_runner_module._alpha158_reference.call_args.args[1:4] == ("csi500", "2017-09-04", "2026-09-14")
    injected_names = [set(call.kwargs) for call in candidate.experiment_workspace.inject_files.call_args_list]
    assert {"model.py"} in injected_names
    assert {"rdagent_general_ptnn.py"} in injected_names
    execute_kwargs = candidate.experiment_workspace.execute.call_args.kwargs
    assert execute_kwargs["qlib_config_name"] == config_name
    run_env = execute_kwargs["run_env"]
    assert run_env["num_features"] == str(base_count + 1)
    assert run_env["optimizer"] == "adamw"
    assert run_env["loss"] == "tail_listnet"
    assert run_env["loss_temperature"] == "0.8"
    assert run_env["tail_fraction"] == "0.15"
    assert run_env["sam_enabled"] == "true"
    assert run_env["sam_adaptive"] == "true"
    assert run_env["batch_mode"] == "date"
    assert run_env["train_shuffle"] == "false"
    assert run_env["train_drop_last"] == "false"
    assert run_env["checkpoint_metric"] == "rank_ic"
    assert run_env["gradient_clip_mode"] == "norm"
    assert run_env["scheduler"] == "none"
    assert run_env["step_len"] == run_env["num_timesteps"] == "31"
