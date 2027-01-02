import pickle
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from loguru import logger as console_logger

from rdagent.app.qlib_rd_loop import quant as quant_module
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.log import rdagent_logger
from rdagent.log.conf import LOG_SETTINGS
from rdagent.log.storage import FileStorage
from rdagent.scenarios.qlib.experiment import quant_experiment, utils
from rdagent.scenarios.qlib.experiment.quant_experiment import QlibQuantScenario
from rdagent.utils.agent.tpl import T


def test_quant_probe_lifetime_and_background_rendering(tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", root)
    monkeypatch.setattr(rdagent_logger, "storage", FileStorage(tmp_path / "trace"))
    probes = []

    def probe(kind, path):
        assert (Path(path) / "runtime_info.py").is_file()
        probes.append(kind)
        return SimpleNamespace(get_truncated_stdout=lambda: kind)

    for kind in ("factor", "model"):
        env = SimpleNamespace(run=lambda entry, path, env, kind=kind: probe(kind, path))
        monkeypatch.setattr(quant_experiment, f"get_{kind}_env", lambda env=env: env)

    scenario = object.__new__(QlibQuantScenario)
    background = scenario.background()
    assert probes == ["factor", "model"]
    assert not list(root.iterdir())
    assert not list((tmp_path / "trace").rglob("*.pkl"))
    assert scenario.background("factor") in background
    assert scenario.background("model") in background
    assert probes == ["factor", "model"] * 2
    assert not list((tmp_path / "trace").rglob("*.pkl"))

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(quant_experiment, "get_factor_env", lambda: SimpleNamespace(run=timeout))
    with pytest.raises(TimeoutError):
        scenario.background("factor")
    assert not list(root.iterdir())


def test_quant_initialization_keeps_components_in_loop_not_standalone_pickles(tmp_path, monkeypatch):
    monkeypatch.setattr(rdagent_logger, "storage", FileStorage(tmp_path))
    monkeypatch.setattr(quant_module, "import_class", lambda name: lambda *args: SimpleNamespace(name=name))
    monkeypatch.setattr(quant_module, "QuantTrace", SimpleNamespace)

    async def run(loop, **kwargs):
        assert loop.trace.scen.name == quant_module.QUANT_PROP_SETTING.scen
        assert loop.factor_coder.name == quant_module.QUANT_PROP_SETTING.factor_coder
        assert loop.model_runner.name == quant_module.QUANT_PROP_SETTING.model_runner
        rdagent_logger.log_object({"chat_model": "test"}, tag="LITELLM_SETTINGS")
        with rdagent_logger.tag("Loop_0.coding.evo_loop_0"):
            rdagent_logger.log_object(["code"], tag="evolving code")
            rdagent_logger.log_object(["feedback"], tag="evolving feedback")

    monkeypatch.setattr(quant_module.QuantRDLoop, "run", run)
    quant_module.main()
    assert sorted(p.parent.parent.name for p in tmp_path.rglob("*.pkl")) == ["evolving code", "evolving feedback"]


@pytest.mark.parametrize("chat_logging, captured", [(True, True), (True, False), (False, True)])
def test_fin_quant_records_statistics_without_duplicate_pickles(tmp_path, monkeypatch, chat_logging, captured):
    monkeypatch.setattr(rdagent_logger, "storage", FileStorage(tmp_path))
    monkeypatch.setattr(quant_module.LLM_SETTINGS, "log_llm_chat_content", chat_logging)
    monkeypatch.setattr(LOG_SETTINGS, "format_console", None)
    console = []

    async def interrupted(**kwargs):
        with rdagent_logger.tag("Loop_2.coding"):
            if chat_logging:
                rdagent_logger.info("sample reply", tag="llm_messages")
            rdagent_logger.log_object({"user": "already logged"}, tag="debug_llm")
            rdagent_logger.log_object({"prompt_tokens": 42}, tag="token_cost")
            rdagent_logger.log_object({"start_time": 12}, tag="time_info")
            rdagent_logger.log_object({"decision": False}, tag="feedback")
        raise TimeoutError

    scenario = SimpleNamespace(refresh_source_data=lambda: None)
    loop = SimpleNamespace(trace=SimpleNamespace(scen=scenario), plan={}, run=interrupted)
    monkeypatch.setattr(quant_module.QuantRDLoop, "load", lambda *args, **kwargs: loop)
    sink = console_logger.add(console.append, format="{message}")
    try:
        with (tmp_path / "execution.log").open("w") as stream, monkeypatch.context() as patch:
            patch.setattr(sys, "stderr", stream if captured else StringIO())
            with pytest.raises(TimeoutError):
                quant_module.main(path="checkpoint")
    finally:
        console_logger.remove(sink)

    expected = ["feedback"] if chat_logging and captured else ["debug_llm", "feedback"]
    assert sorted(p.parent.parent.name for p in tmp_path.rglob("*.pkl")) == expected
    if chat_logging:
        assert any(f"{tmp_path.name}/Loop_2.coding pid=" in msg and "sample reply" in msg for msg in console)
    assert any("Loop_2.coding" in msg and "prompt_tokens" in msg and "42" in msg for msg in console)
    assert any("start_time" in msg and "12" in msg for msg in console)
    assert not any("already logged" in msg for msg in console)

    # A separate replay need not have a captured execution log.
    rdagent_logger.log_object({"user": "replay"}, tag="debug_llm")
    assert len(list((tmp_path / "debug_llm").rglob("*.pkl"))) == 1


def test_only_research_templates_and_structured_records_are_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(rdagent_logger, "storage", FileStorage(tmp_path))
    with rdagent_logger.tag("Loop_2"):
        for tag in ("time_info", "token_cost", "debug_llm", "feedback", "Qlib_execute_log"):
            rdagent_logger.log_object({"value": 42}, tag=tag)
        assert T("utils.prompts:filter_redundant_text.user").r(stdout="test")
        assert T("scenarios.data_science.share:scen.cache_path").r()
        rendered = T("scenarios.qlib.prompts:factor_experiment_output_format").r()
    files = list(tmp_path.rglob("*.pkl"))
    assert sorted(p.parent.parent.name for p in files) == [
        "Qlib_execute_log", "debug_llm", "debug_tpl", "feedback", "time_info", "token_cost",
    ]
    template = next(p for p in files if p.parent.parent.name == "debug_tpl")
    assert pickle.loads(template.read_bytes())["rendered"] == rendered


def test_refresh_source_data_reads_current_docs_without_rebuilding_data(tmp_path, monkeypatch):
    full = tmp_path / "full"
    debug = tmp_path / "debug"
    full.mkdir()
    debug.mkdir()
    monkeypatch.setattr(utils.FACTOR_COSTEER_SETTINGS, "data_folder", str(full))
    monkeypatch.setattr(utils.FACTOR_COSTEER_SETTINGS, "data_folder_debug", str(debug))

    def unexpected_generation():
        raise AssertionError("Refreshing documentation must not regenerate existing data")

    monkeypatch.setattr(utils, "generate_data_folder_from_qlib", unexpected_generation)
    path = debug / "daily_pv.h5"
    frame = pd.DataFrame(
        {"$close": [20.0], "$factor": [2.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2020-01-02"), "SH600000")], names=["datetime", "instrument"]
        ),
    )
    frame.to_hdf(path, key="data")
    before = path.read_bytes()
    readme = debug / "README.md"
    readme.write_text("Old field description.")
    scenario = QlibQuantScenario()
    settings = scenario.experiment_setting
    scenario = pickle.loads(pickle.dumps(scenario))
    readme.write_text("Updated field description: raw_close = $close / $factor.")

    scenario.refresh_source_data()

    description = scenario.get_source_data_desc()
    assert "Updated field description" in description
    assert "Old field description" not in description
    assert "$close: float64" in description
    assert scenario.experiment_setting == settings
    assert path.read_bytes() == before


def test_quant_resume_refreshes_shared_scenario_before_running(monkeypatch):
    scenario = object.__new__(QlibQuantScenario)
    scenario._source_data = "checkpoint data description"
    saved = SimpleNamespace(
        trace=SimpleNamespace(scen=scenario, hist=["accepted experiment"]),
        factor_coder=SimpleNamespace(scen=scenario),
        hypothesis_gen=SimpleNamespace(scen=scenario),
        plan={},
    )
    checkpoint = pickle.dumps(saved)
    loop = pickle.loads(checkpoint)
    reads = []

    def current_description():
        reads.append(True)
        return "current data description"

    monkeypatch.setattr(quant_experiment, "get_data_folder_intro", current_description)
    monkeypatch.setattr(quant_module.QuantRDLoop, "load", lambda *args, **kwargs: loop)
    observed = []

    async def run(**kwargs):
        observed.append(loop.factor_coder.scen.get_source_data_desc())
        assert loop.trace.scen is loop.hypothesis_gen.scen is loop.factor_coder.scen

    loop.run = run
    quant_module.main(path="checkpoint", step_n=0)

    assert observed == ["current data description"]
    assert reads == [True]
    assert loop.trace.hist == ["accepted experiment"]
    assert pickle.loads(checkpoint).trace.scen.get_source_data_desc() == "checkpoint data description"


@pytest.fixture
def source_bundle(tmp_path, monkeypatch):
    import json
    from rdagent.scenarios.qlib.experiment.factor_data_template import generate

    root = tmp_path / "provider"
    (root / "panels").mkdir(parents=True)
    (root / "metadata").mkdir()
    monkeypatch.setenv("QLIB_DATA_DIR", str(root))
    monkeypatch.setenv("QLIB_OUTPUT_DIR", str(tmp_path / "out"))
    codes = ["SH000300", "SH000903", "SH000905", *[f"SH{600000+i}" for i in range(110)]]
    index = pd.MultiIndex.from_product([pd.to_datetime(["2014-12-31", "2015-01-05", "2015-01-06", "2022-01-04"]),
                                        codes], names=["datetime", "instrument"]).delete(230)
    pv = pd.DataFrame(1, index=index, columns=generate.PV, dtype="float32")
    basic = pd.DataFrame(2, index=generate.equities(index), columns=generate.BASIC)
    industry = pd.DataFrame({"industry_code": "C01", "industry_name": "测试", "industry_id": 123,
                             "industry_update_date": pd.Timestamp("2011-01-01")}, index=basic.index)
    industry["industry_code"] = industry["industry_code"].astype("string")
    industry["industry_name"] = industry["industry_name"].astype("string")
    industry["industry_id"] = industry["industry_id"].astype("Int32")
    industry.iloc[0, :3] = pd.NA
    industry.loc[(pd.Timestamp("2015-01-05"), "SH600000"), ["industry_code", "industry_name", "industry_id"]] = pd.NA
    for name, data in (("basic", basic), ("industry", industry)):
        data.to_parquet(root / f"panels/daily_{name}.parquet")
    for name in ("schema", "audit"):
        (root / f"metadata/tier1_{name}.json").write_text(json.dumps(
            {"schema_version": 2, "generation": "g", "rows": len(basic), "status": "review"}))
    monkeypatch.setattr(generate.qlib, "init", lambda provider_uri: None)
    monkeypatch.setattr(generate, "D", SimpleNamespace(
        instruments=lambda: "all", features=lambda *a, **kw: pv.loc[kw.get("start_time"):kw.get("end_time")].swaplevel()))
    full, debug = tmp_path / "full", tmp_path / "debug"
    monkeypatch.setattr(utils.FACTOR_COSTEER_SETTINGS, "data_folder", str(full))
    monkeypatch.setattr(utils.FACTOR_COSTEER_SETTINGS, "data_folder_debug", str(debug))
    return generate, root, full, debug, pv


def test_generate_publish_and_stable_description(source_bundle, monkeypatch):
    generate, root, full, debug, pv = source_bundle

    def run(local_path, entry, env):
        generate.generate(local_path)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(prepare=lambda: None, run=run))
    full.mkdir()
    (full / "obsolete.tmp").touch()
    utils.generate_data_folder_from_qlib()
    for folder, source in ((full, pv), (debug, pv.loc[generate.DEBUG_START:generate.DEBUG_END])):
        assert {p.name for p in folder.iterdir()} == {"daily_pv.h5", "daily_basic.h5", "daily_industry.h5", "README.md"}
        if folder == debug:
            # Debug preserves the full cross-section (>100 instruments) without truncation.
            assert source.index.get_level_values("instrument").nunique() == 113
        pd.testing.assert_frame_equal(pd.read_hdf(folder / "daily_pv.h5", "data"), source)
        for panel in generate.PANELS:
            path = folder / f"{panel}.h5"
            actual = pd.read_hdf(path, "data")
            assert actual.index.equals(generate.equities(source.index))
            assert list(actual) == generate.PANELS[panel]
            if panel == "daily_basic":
                assert actual.dtypes.eq("float32").all()
            else:
                assert actual.dtypes.astype(str).to_dict() == generate.INDUSTRY
                for col in ("industry_code", "industry_name"):
                    arr = actual[col].to_numpy()
                    assert not any(v is pd.NA for v in arr)
                    assert (arr != "").dtype == bool
            assert utils.get_file_desc(path) == utils.get_file_desc(path)
            assert all(f"{k}: {v}" in utils.get_file_desc(path) for k, v in actual.dtypes.items())
    original = (full / "daily_pv.h5").read_bytes()
    for code in (2, 0):
        monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(
            prepare=lambda: None, run=lambda **kwargs: SimpleNamespace(exit_code=code, stdout="failure")))
        with pytest.raises(RuntimeError, match="exited|Missing"):
            utils.generate_data_folder_from_qlib()
        assert (full / "daily_pv.h5").read_bytes() == original


def test_generate_rejects_wrong_grid_partial_and_skips_absent(source_bundle, tmp_path):
    generate, root, *rest = source_bundle
    path = root / "panels/daily_industry.parquet"
    pd.read_parquet(path).rename(index={"SH600000": "SH599999"}, level=1).sort_index().to_parquet(path)
    with pytest.raises(ValueError, match="equity grid"):
        generate.generate()
    path.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        generate.generate()
    for path in root.glob("*/*"):
        path.unlink()
    out = tmp_path / "legacy"
    generate.generate(out)
    assert sorted(p.name for p in out.iterdir()) == ["daily_pv_all.h5", "daily_pv_debug.h5"]


@pytest.mark.parametrize("field,value", [("status", "pending"), ("generation", "other"),
                                         ("schema_version", 1), ("rows", 0)])
def test_generator_rejects_unaudited_store(source_bundle, field, value):
    import json

    generate, root, *_ = source_bundle
    path = root / "metadata/tier1_audit.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError):
        generate.generate()


def test_bundle_publication_rolls_back_both_folders(source_bundle, monkeypatch):
    generate, _, full, debug, _ = source_bundle

    def run(local_path, **kwargs):
        generate.generate(local_path)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(prepare=lambda: None, run=run))
    for folder in (full, debug):
        folder.mkdir()
        (folder / "README.md").write_text(folder.name)
    rename = Path.rename

    def fail_debug(path, target):
        if path.name == "new" and target == debug:
            raise OSError("simulated failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_debug)
    with pytest.raises(OSError, match="simulated failure"):
        utils.generate_data_folder_from_qlib()
    for folder in (full, debug):
        assert list(folder.iterdir()) == [folder / "README.md"]
        assert (folder / "README.md").read_text() == folder.name


def test_factor_resume_refreshes_description(monkeypatch):
    from rdagent.app.qlib_rd_loop import factor
    from rdagent.scenarios.qlib.experiment import factor_experiment

    scenario = object.__new__(factor_experiment.QlibFactorScenario)
    scenario._source_data = "old"
    monkeypatch.setattr(factor_experiment, "get_data_folder_intro", lambda: "refreshed")

    async def run(**kwargs):
        assert scenario.get_source_data_desc() == "refreshed"

    loop = SimpleNamespace(trace=SimpleNamespace(scen=scenario), run=run)
    monkeypatch.setattr(factor.FactorRDLoop, "load", lambda *args, **kwargs: loop)
    factor.main(path="synthetic", step_n=0)


def add_margin(bundle):
    import hashlib
    import json

    generate, root, _, _, pv = bundle
    dates = pv.index.levels[0]
    (root / "calendars").mkdir()
    (root / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")))
    index = generate.equities(pv.index)
    raw = pd.DataFrame({c: range(len(index)) for c in generate.MARGIN}, index=index, dtype="float32")
    path = root / "panels/daily_margin.parquet"
    raw.to_parquet(path)
    doc = dict(schema_version=1, generation="m", status="passed", rows=len(raw),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for name in ("schema", "audit"):
        (root / f"metadata/margin_{name}.json").write_text(json.dumps(doc))
    return raw


@pytest.mark.parametrize("tier", [True, False])
def test_margin_calendar_shift_and_published_description(source_bundle, monkeypatch, tier):
    generate, root, full, debug, pv = source_bundle
    if not tier:
        for path in root.glob("*/*"):
            path.unlink()
    raw = add_margin(source_bundle)

    def run(local_path, **kwargs):
        generate.generate(local_path)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(prepare=lambda: None, run=run))
    utils.generate_data_folder_from_qlib()
    # Independent calendar reference, including the gap in one stock's history.
    dates = pv.index.levels[0]
    expected = raw.loc[:dates[-2]].rename(index=dict(zip(dates, dates[1:])), level=0).reindex(raw.index)
    for folder in (full, debug):
        keys = generate.equities(pd.read_hdf(folder / "daily_pv.h5").index)
        actual = pd.read_hdf(folder / "daily_margin.h5")
        pd.testing.assert_frame_equal(actual, expected.loc[keys], check_exact=True)
        assert (folder / "daily_basic.h5").exists() == tier
        for path in folder.glob("*.h5"):
            with pd.HDFStore(path, mode="r") as store:
                attrs = store.get_storer("data").attrs
                assert attrs.tier1_generation == ("g" if tier else None)
                assert attrs.margin_generation == "m" and attrs.margin_disclosure_lag == 1
    assert actual.iloc[0, 0] == raw.iloc[0, 0]
    monkeypatch.setattr(pd, "read_hdf", lambda *a, **k: pytest.fail("unexpected full read"))
    description = utils.get_data_folder_intro()
    assert all(f"{c}: float32" in description for c in generate.MARGIN)
    assert all(code in description for code in ("SH000300", "SH000903", "SH000905"))


@pytest.mark.parametrize("fault", ["missing", "checksum", "generation", "status", "rows", "schema_version"])
def test_margin_store_validation(source_bundle, fault):
    import json

    generate, root, *_ = source_bundle
    add_margin(source_bundle)
    path = root / "metadata/margin_audit.json"
    if fault == "missing":
        path.unlink()
    elif fault == "checksum":
        with (root / "panels/daily_margin.parquet").open("ab") as stream:
            stream.write(b"x")
    else:
        path.write_text(json.dumps({**json.loads(path.read_text()), fault: 0}))
    with pytest.raises(ValueError, match="(?i)margin"):
        generate.generate()


@pytest.mark.parametrize("fault", ["columns", "duplicate", "unsorted", "grid", "rows"])
def test_margin_invalid_data_with_matching_digest(source_bundle, fault):
    import hashlib
    import json

    generate, root, *_ = source_bundle
    raw = add_margin(source_bundle)
    if fault == "columns":
        raw = raw.iloc[:, ::-1]
    elif fault == "duplicate":
        raw = pd.concat([raw.iloc[:1], raw.iloc[:-1]])
    elif fault == "unsorted":
        raw = raw.iloc[::-1]
    elif fault == "grid":
        raw = raw.rename(index={"SH600000": "SH599999"}, level=1)
    else:
        raw = raw.iloc[1:]
    path = root / "panels/daily_margin.parquet"
    raw.to_parquet(path)
    for doc in (root / "metadata").glob("margin_*.json"):
        doc.write_text(json.dumps({**json.loads(doc.read_text()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="columns|duplicate|grid|row count"):
        generate.generate()


@pytest.mark.parametrize("attribute,value", [("margin_generation", "other"), ("margin_disclosure_lag", 0)])
def test_staged_margin_mismatch_blocks_publication(source_bundle, monkeypatch, attribute, value):
    generate, _, full, debug, _ = source_bundle
    add_margin(source_bundle)

    def run(local_path, **kwargs):
        generate.generate(local_path)
        with pd.HDFStore(Path(local_path) / "daily_pv_debug.h5") as store:
            setattr(store.get_storer("data").attrs, attribute, value)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(prepare=lambda: None, run=run))
    with pytest.raises(RuntimeError, match="(?i)margin"):
        utils.generate_data_folder_from_qlib()
    assert not full.exists() and not debug.exists()


def add_optional_panel(bundle, key, generation="g1", value=1.5):
    import hashlib
    import json

    generate, root, _, _, pv = bundle
    panel_name, cols = generate.OPTIONAL_PANELS[key]
    index = generate.equities(pv.index)
    raw = pd.DataFrame({c: value for c in cols}, index=index, dtype="float32")
    path = root / f"panels/{panel_name}.parquet"
    raw.to_parquet(path)
    schema = dict(
        schema_version=1, generation=generation, status="passed", rows=len(raw),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    audit = dict(schema_version=1, generation=generation, status="passed", rows=len(raw))
    (root / f"metadata/{key}_schema.json").write_text(json.dumps(schema))
    (root / f"metadata/{key}_audit.json").write_text(json.dumps(audit))
    return raw


def test_moneyflow_and_fundamental_publish_description_and_cache_digest(source_bundle, monkeypatch):
    from rdagent.components.coder.factor_coder.factor import source_bundle_digest

    generate, root, full, debug, pv = source_bundle
    mf_raw = add_optional_panel(source_bundle, "moneyflow", generation="mf1", value=2.5)
    fn_raw = add_optional_panel(source_bundle, "fundamental", generation="fn1", value=0.25)

    def run(local_path, **kwargs):
        generate.generate(local_path)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(utils, "QlibCondaEnv", lambda conf: SimpleNamespace(prepare=lambda: None, run=run))
    utils.generate_data_folder_from_qlib()

    for folder in (full, debug):
        keys = generate.equities(pd.read_hdf(folder / "daily_pv.h5").index)
        pd.testing.assert_frame_equal(pd.read_hdf(folder / "daily_moneyflow.h5"), mf_raw.loc[keys], check_exact=True)
        pd.testing.assert_frame_equal(pd.read_hdf(folder / "daily_fundamental.h5"), fn_raw.loc[keys], check_exact=True)
        for path in folder.glob("*.h5"):
            with pd.HDFStore(path, mode="r") as store:
                attrs = store.get_storer("data").attrs
                assert attrs.moneyflow_generation == "mf1"
                assert attrs.fundamental_generation == "fn1"

    digest_before = source_bundle_digest(full)
    # Changing generation must invalidate source_bundle_digest even if values match
    add_optional_panel(source_bundle, "moneyflow", generation="mf2", value=2.5)
    utils.generate_data_folder_from_qlib()
    assert source_bundle_digest(full) != digest_before

    # Schema description uses header-only fast path without full read_hdf
    monkeypatch.setattr(pd, "read_hdf", lambda *a, **k: pytest.fail("unexpected full read"))
    description = utils.get_data_folder_intro()
    assert all(f"{c}: float32" in description for c in generate.MONEYFLOW)
    assert all(f"{c}: float32" in description for c in generate.FUNDAMENTAL)
    assert "daily_moneyflow.h5" in description and "daily_fundamental.h5" in description


def test_generate_aligns_to_common_panel_end_when_one_panel_trails(source_bundle, tmp_path):
    import json

    generate, root, _, _, pv = source_bundle
    # Truncate tier1 basic & industry to 2015-01-06 while pv and moneyflow extend to 2022-01-04
    cutoff = "2015-01-06"
    for name in ("basic", "industry"):
        p = root / f"panels/daily_{name}.parquet"
        df = pd.read_parquet(p).loc[:cutoff]
        df.index = df.index.remove_unused_levels()
        df.to_parquet(p)
        n_rows = len(df)
    for name in ("schema", "audit"):
        p = root / f"metadata/tier1_{name}.json"
        doc = json.loads(p.read_text())
        doc["rows"] = n_rows
        doc["scope"] = {"start": "2014-12-31", "end": cutoff}
        p.write_text(json.dumps(doc))
    add_optional_panel(source_bundle, "moneyflow", generation="mf1", value=3.0)
    out = tmp_path / "common_out"
    generate.generate(out)
    pv_out = pd.read_hdf(out / "daily_pv_all.h5", "data")
    mf_out = pd.read_hdf(out / "daily_moneyflow_all.h5", "data")
    assert pv_out.index.get_level_values("datetime").max() == pd.Timestamp(cutoff)
    assert mf_out.index.equals(generate.equities(pv_out.index))
