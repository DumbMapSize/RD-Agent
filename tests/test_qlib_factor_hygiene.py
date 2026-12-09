from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml
from qlib.contrib.data.loader import Alpha158DL

from rdagent.components.coder.CoSTEER.evaluators import CoSTEERMultiFeedback
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.exception import FactorEmptyError
from rdagent.scenarios.qlib.developer import factor_runner as factors
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.experiment.feature_processors import Alpha158CoreDL


@pytest.fixture
def library():
    dates = pd.bdate_range("2026-01-05", periods=5)
    index = pd.MultiIndex.from_product([dates, list("abcd")], names=["datetime", "instrument"])
    alpha = pd.DataFrame({"BETA60": np.tile([-3., -1., 1., 3.], len(dates))}, index=index)
    sota = pd.DataFrame({"accepted": np.tile([1., -1., -1., 1.], len(dates))}, index=index)
    new = pd.DataFrame({
        "inf": np.r_[np.inf, np.ones(19)],
        "sparse": np.r_[[1., 2., 3., 4.], np.full(16, np.nan)],
        "daily_constant": np.repeat(np.arange(5.), 4),
        "alpha_negative": np.tile([3., 1., -1., -3.], len(dates)),
        "sota_alternating_sign": np.repeat([1, -1, 1, -1, 1], 4) * sota["accepted"],
        "novel": np.tile([1., -3., 3., -1.], len(dates)),
        "novel_copy": np.tile([-2., 6., -6., 2.], len(dates)),
    }, index=index)
    return new, sota, alpha


def test_hygiene_checks_alpha_and_sota_and_retains_first_novel_factor(library):
    new, sota, alpha = library
    retained, rejected = factors._filter_new_factors(new, sota, alpha)
    pd.testing.assert_frame_equal(retained, new[["novel"]])
    assert rejected == {
        "inf": "contains non-finite inf",
        "sparse": "coverage 0.20 < 0.50",
        "daily_constant": "constant cross-section",
        "alpha_negative": "|corr|=1.00 >= 0.95 with BETA60",
        "sota_alternating_sign": "|corr|=1.00 >= 0.95 with accepted",
        "novel_copy": "|corr|=1.00 >= 0.95 with novel",
    }


@pytest.mark.parametrize("reversed_input", ["new", "sota", "alpha158"])
def test_hygiene_normalizes_reversed_index_levels(library, reversed_input):
    new, sota, alpha = library
    expected, expected_rejections = factors._filter_new_factors(new, sota, alpha)
    frames = {"new": new, "sota": sota, "alpha158": alpha}
    frames[reversed_input] = frames[reversed_input].reorder_levels(["instrument", "datetime"])

    retained, rejected = factors._filter_new_factors(**frames)

    pd.testing.assert_frame_equal(retained, expected)
    assert rejected == expected_rejections


def test_coverage_uses_reference_and_accepts_the_threshold(library):
    new, _, alpha = library
    sparse_rows = new[["novel"]].iloc[:4]
    retained, rejected = factors._filter_new_factors(sparse_rows, None, alpha)
    assert retained.empty and rejected["novel"] == "coverage 0.20 < 0.50"
    assert factors._filter_new_factors(sparse_rows, None, None)[1] == {}

    alpha = alpha.iloc[4:].assign(BETA60=np.nan)
    at_threshold = new[["novel"]].copy()
    at_threshold.loc[alpha.index[8:], "novel"] = np.nan
    retained, rejected = factors._filter_new_factors(at_threshold, None, alpha)
    assert rejected == {}
    pd.testing.assert_frame_equal(retained, at_threshold)


def test_infinity_is_checked_only_inside_reference_universe(library):
    new, _, alpha = library
    alpha = alpha.loc[alpha.index.get_level_values("instrument") != "a"]
    candidate = new[["novel"]].copy()
    candidate.loc[new.index[0], "novel"] = np.inf

    retained, rejected = factors._filter_new_factors(candidate, None, alpha)

    assert rejected == {}
    pd.testing.assert_frame_equal(retained, candidate)

    candidate.loc[alpha.index[0], "novel"] = -np.inf
    retained, rejected = factors._filter_new_factors(candidate, None, alpha)

    assert retained.empty
    assert rejected == {"novel": "contains non-finite inf"}


def test_dispersion_threshold_and_single_stock_fallback(library):
    new, _, _ = library
    single_stock = new.loc[(slice(None), ["a"]), ["daily_constant"]].assign(constant=2.0)
    retained, rejected = factors._filter_new_factors(single_stock, None, None)
    assert retained.columns.tolist() == ["daily_constant"]
    assert rejected == {"constant": "constant cross-section"}
    almost_constant = new[["novel"]] * 1e-14 + 3
    assert factors._filter_new_factors(almost_constant, None, None)[1] == {"novel": "constant cross-section"}


def test_daily_correlations_use_pairwise_complete_rows(library):
    new, sota, alpha = library
    refs = pd.concat([alpha, sota], axis=1)
    new = new[["novel", "alpha_negative"]].copy()
    new.iloc[[0, 5, 8], 0] = np.nan
    refs.iloc[[1, 6, 10], 1] = np.nan
    refs.iloc[:4, 0] = 0
    expected = np.array([
        [pd.concat([new[x], refs[y]], axis=1).groupby(level="datetime")
         .apply(lambda day: day[x].corr(day[y])).abs().mean() for y in refs]
        for x in new
    ])
    np.testing.assert_allclose(factors._daily_mean_abs_corr(new, refs), expected, atol=1e-12)


@pytest.mark.parametrize("loader_class,count", [(Alpha158CoreDL, 59), (Alpha158DL, 158)])
def test_alpha158_reference_uses_workspace_and_caches(monkeypatch, tmp_path, library, loader_class, count):
    import qlib

    _, _, alpha = library
    config = {
        "market": "csi500",
        "qlib_init": {"provider_uri": str(tmp_path), "region": "cn"},
        "data_handler_config": {"start_time": "2021-02-01", "end_time": "2026-09-14", "instruments": "csi500"},
    }
    config["data_handler_config"]["data_loader"] = {
        "class": "NestedDataLoader",
        "kwargs": {"dataloader_l": [{"class": f"{loader_class.__module__}.{loader_class.__name__}"}]},
    }
    path = tmp_path / "conf_combined_factors.yaml"
    path.write_text(yaml.safe_dump(config))
    exp = SimpleNamespace(experiment_workspace=SimpleNamespace(workspace_path=tmp_path))
    init = Mock()
    def load_features(loader, **kwargs):
        assert type(loader) is loader_class
        names = loader.fields["feature"][1]
        return pd.concat({"feature": pd.DataFrame(0.0, index=alpha.index, columns=names)}, axis=1)

    load = Mock(side_effect=load_features)
    monkeypatch.setattr(qlib, "init", init)
    monkeypatch.setattr(Alpha158DL, "load", lambda loader, **kwargs: load(loader, **kwargs))
    factors._alpha158_reference.cache_clear()
    try:
        first = factors._load_alpha158_reference(exp)
        assert first.columns.tolist() == loader_class.get_feature_config()[1]
        assert len(first.columns) == count
        assert factors._load_alpha158_reference(exp) is first
        assert load.call_count == 1
        assert load.call_args.kwargs == dict(instruments="csi500", start_time="2021-02-01", end_time="2026-09-14")
        init.assert_called_once_with(provider_uri=str(tmp_path), region="cn", expression_cache=None, dataset_cache=None)
        load.side_effect = FileNotFoundError("missing QLib data")
        config["data_handler_config"]["start_time"] = "2022-03-01"
        path.write_text(yaml.safe_dump(config))
        assert factors._load_alpha158_reference(exp) is None
    finally:
        factors._alpha158_reference.cache_clear()


@pytest.mark.parametrize("config_on_disk", [True, False])
def test_alpha158_reference_uses_frozen_provider(monkeypatch, tmp_path, library, config_on_disk):
    _, _, alpha = library
    config_name = "conf_combined_factors.yaml"
    config = {
        "qlib_init": {"provider_uri": "~/.qlib/qlib_data/cn_data", "region": "cn"},
        "data_handler_config": {"start_time": "2022-03-01", "end_time": "2023-08-31", "instruments": "csi300"},
    }
    workspace = SimpleNamespace(
        workspace_path=tmp_path,
        provider=tmp_path / "frozen",
        file_dict={config_name: yaml.safe_dump(config)},
    )
    if config_on_disk:
        config["data_handler_config"]["instruments"] = "csi500"
        (tmp_path / config_name).write_text(yaml.safe_dump(config), encoding="utf-8")
    reference = Mock(return_value=alpha)
    monkeypatch.setattr(factors, "_alpha158_reference", reference)

    assert factors._load_alpha158_reference(SimpleNamespace(experiment_workspace=workspace)) is alpha

    reference.assert_called_once()
    init_config, market, start, end = reference.call_args.args
    assert yaml.safe_load(init_config) == {"provider_uri": str(workspace.provider), "region": "cn"}
    assert market == ("csi500" if config_on_disk else "csi300")
    assert (start, end) == ("2022-03-01", "2023-08-31")


@pytest.mark.parametrize("all_rejected", [True, False])
def test_develop_filters_before_writing_and_keeps_experiment_state_aligned(monkeypatch, tmp_path, library, all_rejected):
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "workspaces")
    new, _, alpha = library
    if all_rejected:
        new = new.drop(columns=["novel", "novel_copy"])
    else:
        new = new.drop(columns=["sota_alternating_sign"])
    baseline = QlibFactorExperiment(sub_tasks=[])
    baseline.result = pd.Series({"IC": 0.01})
    workspaces = [
        SimpleNamespace(name=name, execute=Mock(return_value=("ok", new[[name]]))) for name in new
    ]
    execute = Mock(return_value=(pd.Series({"IC": 0.02}), "ok"))
    candidate = QlibFactorExperiment(
        based_experiments=[baseline],
        sub_tasks=[SimpleNamespace(factor_name=name) for name in new],
    )
    candidate.sub_workspace_list = workspaces
    candidate.prop_dev_feedback = CoSTEERMultiFeedback([SimpleNamespace(name=name) for name in new])
    candidate.experiment_workspace = SimpleNamespace(workspace_path=tmp_path, execute=execute)
    monkeypatch.setattr(factors, "_load_alpha158_reference", Mock(return_value=alpha))
    monkeypatch.setattr(
        "rdagent.scenarios.qlib.developer.utils.multiprocessing_wrapper",
        lambda jobs, n: [func(*args) for func, args in jobs],
    )
    runner = factors.QlibFactorRunner(SimpleNamespace())
    target = tmp_path / "combined_factors_df.parquet"

    if all_rejected:
        # Give the last otherwise novel column insufficient coverage.
        workspaces[-1].execute.return_value = ("ok", new.iloc[:1, [-1]])
        with pytest.raises(FactorEmptyError) as raised:
            runner.develop(candidate)
        error = str(raised.value)
        for reason in (
            "inf: contains non-finite inf", "sparse: coverage 0.20 < 0.50",
            "daily_constant: constant cross-section", "alpha_negative: |corr|=1.00 >= 0.95 with BETA60",
        ):
            assert reason in error
        execute.assert_not_called()
        assert not target.exists()
    else:
        runner.develop(candidate)
        execute.assert_called_once()
        assert pd.read_parquet(target).columns.tolist() == [("feature", "novel")]
    retained = [] if all_rejected else ["novel"]
    assert [task.factor_name for task in candidate.sub_tasks] == retained
    assert [ws.name for ws in candidate.sub_workspace_list] == retained
    assert [fb.name for fb in candidate.prop_dev_feedback] == retained
