import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def session_trace(tmp_path_factory):
    pytest.importorskip("rdagent.log")
    from rdagent.log import rdagent_logger
    from rdagent.log.conf import LOG_SETTINGS

    path = Path(LOG_SETTINGS.trace_path)
    assert path.is_relative_to(tmp_path_factory.getbasetemp())
    assert rdagent_logger.storage.path == path
    rdagent_logger.log_object("setup", tag="isolation")
    assert list((path / "isolation").rglob("*.pkl"))
    yield path
    assert Path(LOG_SETTINGS.trace_path) == rdagent_logger.storage.path == path


def test_trace_switches_to_test_directory(session_trace, tmp_path):
    from rdagent.log import rdagent_logger
    from rdagent.log.conf import LOG_SETTINGS

    log_dir = Path.cwd() / "log"
    before = {p for p in log_dir.glob("*") if p.is_dir()}
    trace = Path(LOG_SETTINGS.trace_path)
    assert trace != session_trace
    assert trace.is_relative_to(tmp_path)
    assert rdagent_logger.storage.path == trace

    rdagent_logger.log_object("test", tag="isolation")

    assert list((trace / "isolation").rglob("*.pkl"))
    assert {p for p in log_dir.glob("*") if p.is_dir()} == before
    assert "LOG_TRACE_PATH" not in os.environ
