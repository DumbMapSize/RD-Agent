"""Keep RD-Agent's process-wide trace logger out of the working directory."""

from pathlib import Path

import pytest


def _redirect_trace(patch: pytest.MonkeyPatch, path: Path) -> None:
    try:
        from rdagent.log import rdagent_logger
        from rdagent.log.conf import LOG_SETTINGS
        from rdagent.log.storage import FileStorage
    except ImportError:
        return

    patch.setattr(LOG_SETTINGS, "trace_path", str(path))
    patch.setattr(rdagent_logger, "storage", FileStorage(path))
    for storage in rdagent_logger.other_storages:
        if hasattr(storage, "path"):
            patch.setattr(storage, "path", str(path) if isinstance(storage.path, str) else path)


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    # Cover collection and higher-scoped fixtures before tmp_path is available.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    _redirect_trace(patch, config._tmp_path_factory.mktemp("rdagent"))


@pytest.fixture(autouse=True)
def _isolate_rdagent_trace(tmp_path, monkeypatch):
    _redirect_trace(monkeypatch, tmp_path / "rdagent")
