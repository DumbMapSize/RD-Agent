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
