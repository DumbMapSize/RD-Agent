import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import qlib
import yaml
from jinja2 import Template
from qlib.contrib.data.loader import Alpha158DL
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import QlibDataLoader
from qlib.utils import init_instance_by_config

from rdagent.scenarios.qlib.experiment import feature_processors
from rdagent.scenarios.qlib.experiment.feature_processors import Alpha158Core, Alpha158CoreDL, CSRiskNeutralizeLabel
from rdagent.scenarios.qlib.experiment.model_training import build_model_run_env


TEMPLATE_ROOT = Path(__file__).resolve().parents[1] / "rdagent/scenarios/qlib/experiment"
TEMPLATES = (
    "factor_template/conf_baseline.yaml",
    "factor_template/conf_combined_factors.yaml",
    "factor_template/conf_combined_factors_sota_model.yaml",
    "model_template/conf_baseline_factors_model.yaml",
    "model_template/conf_sota_factors_model.yaml",
)


def test_core_loader_round_trip_and_raw_risk_lookup_parity(tmp_path):
    dates = pd.bdate_range("2025-01-02", periods=80)
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")) + "\n")
    instrument = "SH600000"
    folder = tmp_path / "features" / instrument.lower()
    folder.mkdir(parents=True)
    rng = np.random.default_rng(42)
    close = rng.uniform(10, 20, len(dates))
    for field, values in {
        "open": close * 0.99, "close": close, "high": close * 1.01, "low": close * 0.98,
        "vwap": close, "volume": rng.uniform(1e6, 2e6, len(dates)),
    }.items():
        np.r_[0, values].astype("<f4").tofile(folder / f"{field}.day.bin")
    qlib.init(provider_uri=str(tmp_path), expression_cache=None, dataset_cache=None, kernels=1)

    legacy = Alpha158DL().load([instrument], dates[61], dates[-2])
    loader = Alpha158CoreDL(config={"label": (["Ref($close, -1)/$close - 1"], ["LABEL0"])})
    core = pickle.loads(pickle.dumps(loader)).load([instrument], dates[61], dates[-2])
    expected_names = list(legacy["feature"].columns[:9]) + [
        f"{family}{window}"
        for family in ("ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD")
        for window in (5, 10, 20, 30, 60)
    ]
    assert len(expected_names) == 59
    assert core.columns.tolist() == [("feature", name) for name in expected_names] + [("label", "LABEL0")]
    pd.testing.assert_frame_equal(core["feature"], legacy["feature"][expected_names], check_exact=True)
    processor = CSRiskNeutralizeLabel()
    missing = core.drop(columns=[("feature", name) for name in processor.risk_features])
    expected = processor._risk_values(legacy)
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(processor._risk_values(missing), expected)


@pytest.mark.parametrize("relative_path", TEMPLATES)
@pytest.mark.parametrize("factor_kind", ["float32_zero", "float64_zero", "float64_nan", "float64_varying", "int64"])
def test_research_templates_preserve_values_and_use_the_same_column_order(
    relative_path, factor_kind, monkeypatch, tmp_path
):
    path = TEMPLATE_ROOT / relative_path
    env = build_model_run_env({}, "Tabular", num_features=60)
    config = yaml.safe_load(Template(path.read_text()).render(**env))
    segments = config["task"]["dataset"]["kwargs"]["segments"]
    dates = pd.to_datetime([segments["train"][0], segments["train"][1], segments["test"][0]])
    index = pd.MultiIndex.from_product(
        [dates, ["SH600000", "SH600001", "SH600002", "SH600003"]],
        names=["datetime", "instrument"],
    )
    names = Alpha158CoreDL.get_feature_config()[1]
    columns = pd.MultiIndex.from_tuples([*(("feature", name) for name in names), ("label", "LABEL0")])
    raw = pd.DataFrame(
        np.random.default_rng(42).normal(size=(len(index), len(columns))).astype("float32"),
        index=index,
        columns=columns,
    )
    raw.iloc[0, 0] = np.nan
    raw.iloc[-1, -1] = np.nan

    def load_group(self, instruments, exprs, names, start_time=None, end_time=None, gp_name=None):
        if gp_name == "label":
            assert exprs[0].replace(" ", "") == "Ref($close,-2)/Ref($open,-1)-1"
            return raw[gp_name].set_axis(names, axis=1).copy()
        return raw[gp_name].loc[:, names].copy()

    def load_liquidity(instruments, fields, **kwargs):
        return pd.DataFrame(1.0, index=index.swaplevel(), columns=fields)

    monkeypatch.setattr(QlibDataLoader, "load_group_df", load_group)
    monkeypatch.setattr(
        feature_processors,
        "D",
        SimpleNamespace(features=load_liquidity),
    )
    monkeypatch.chdir(path.parent)
    handler_config = config["task"]["dataset"]["kwargs"]["handler"]
    loader = handler_config["kwargs"].get("data_loader", {})
    extra_columns = pd.MultiIndex.from_tuples([("feature", "AAA_test_factor")])
    factor_path = tmp_path / "combined_factors_df.parquet"
    factor_values = {
        "float32_zero": np.zeros(len(index), dtype="float32"),
        "float64_zero": np.zeros(len(index), dtype="float64"),
        "float64_nan": np.full(len(index), np.nan, dtype="float64"),
        "float64_varying": np.linspace(-0.123456789, 0.987654321, len(index)),
        "int64": np.arange(len(index), dtype="int64"),
    }[factor_kind]
    pd.DataFrame(factor_values, index=index, columns=extra_columns).to_parquet(factor_path)
    for child in loader.get("kwargs", {}).get("dataloader_l", []):
        if child["class"].endswith("StaticDataLoader"):
            child["kwargs"]["config"] = str(factor_path)

    handler = init_instance_by_config(handler_config)
    assert handler._data.columns.tolist() == sorted(handler._data.columns.tolist())

    reference = Alpha158Core(
        instruments="csi300",
        start_time=segments["train"][0],
        end_time=segments["test"][1],
        fit_start_time=segments["train"][0],
        fit_end_time=segments["train"][1],
        infer_processors=[
            {
                "class": "Float64Features",
                "module_path": "rdagent.scenarios.qlib.experiment.feature_processors",
            },
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ],
        learn_processors=handler_config["kwargs"]["learn_processors"],
        label=[["Ref($close, -2) / Ref($open, -1) - 1"], ["LABEL0"]],
    )
    for data_key in (DataHandlerLP.DK_R, DataHandlerLP.DK_I, DataHandlerLP.DK_L):
        actual = handler.fetch(data_key=data_key, col_set=DataHandlerLP.CS_RAW).drop(
            columns=extra_columns.tolist(), errors="ignore"
        )
        expected = reference.fetch(data_key=data_key, col_set=DataHandlerLP.CS_RAW).sort_index(axis=1)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    if config["task"]["model"]["class"] == "GeneralPTNN":
        assert config["task"]["model"]["kwargs"]["pt_model_kwargs"]["num_features"] == len(handler._data["feature"].columns)

    actual_norm = handler.infer_processors[1]
    reference_norm = reference.infer_processors[1]
    indices = actual_norm.cols.get_indexer(reference_norm.cols)
    assert (indices >= 0).all()
    np.testing.assert_array_equal(actual_norm.mean_train[indices], reference_norm.mean_train)
    np.testing.assert_array_equal(actual_norm.std_train[indices], reference_norm.std_train)
    assert actual_norm.mean_train.dtype == np.dtype("float64")
    assert actual_norm.std_train.dtype == np.dtype("float64")
