import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import yaml
from jinja2 import Template, TemplateError
from mlflow.tracking import MlflowClient

from rdagent.components.coder.model_coder.conf import MODEL_COSTEER_SETTINGS
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.experiment import FBWorkspace
from rdagent.log import rdagent_logger as logger
from rdagent.utils.env import QlibCondaConf, QlibCondaEnv, QTDockerEnv

_TRAINING_METRIC_VALUE_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_CHECKPOINT_METRIC_PATTERN = r"(?:loss|ic|rank_ic|icir|topk_precision@\d+)"
_TRAINING_SCORE_PATTERN = rf"(?:{_TRAINING_METRIC_VALUE_PATTERN}|unavailable)"
_MULTI_FOLD_RUN_PATTERN = re.compile(r"^Multi-fold run: fold=.+; seed=-?\d+$")
_TRAINING_LOG_SUMMARY_PATTERNS = (
    re.compile(
        rf"^RD-Agent training context \(authoritative\): optimizer=(?:adam|adamw|sgd); "
        rf"loss=(?:mse|mae|huber|pairwise|listnet|tail_listnet|ordinal); batch_mode=(?:sample|date); "
        rf"checkpoint={_CHECKPOINT_METRIC_PATTERN}; direction=(?:minimize|maximize); "
        rf"scheduler=(?:none|plateau); scheduler_monitor=(?:none|valid_loss); epochs=\d+; "
        rf"early_stop_patience=\d+$"
    ),
    re.compile(
        rf"^Epoch\d+: train_loss={_TRAINING_METRIC_VALUE_PATTERN}; "
        rf"valid_loss={_TRAINING_METRIC_VALUE_PATTERN}; lr={_TRAINING_METRIC_VALUE_PATTERN}$"
    ),
    re.compile(
        rf"^Epoch\d+: train_loss={_TRAINING_METRIC_VALUE_PATTERN}; "
        rf"valid_loss={_TRAINING_METRIC_VALUE_PATTERN}; "
        rf"train_(?P<metric>{_CHECKPOINT_METRIC_PATTERN})={_TRAINING_SCORE_PATTERN}; "
        rf"valid_(?P=metric)={_TRAINING_SCORE_PATTERN}; lr={_TRAINING_METRIC_VALUE_PATTERN}$"
    ),
    re.compile(rf"^early stop: checkpoint={_CHECKPOINT_METRIC_PATTERN}; patience=\d+; epoch=\d+$"),
    re.compile(
        rf"^best checkpoint: metric={_CHECKPOINT_METRIC_PATTERN}; direction=(?:minimize|maximize); "
        rf"value={_TRAINING_METRIC_VALUE_PATTERN}; epoch=\d+$"
    ),
    # Keep QLib's original loss-only output readable for runs that use the base fit loop.
    re.compile(
        rf"^Epoch\d+: train {_TRAINING_METRIC_VALUE_PATTERN}, valid {_TRAINING_METRIC_VALUE_PATTERN}$"
    ),
    re.compile(rf"^best score: {_TRAINING_METRIC_VALUE_PATTERN} @ \d+ epoch$"),
)
_QLIB_INFO_LOG_PREFIX = r"^\[\d+:[^\]]+\]\(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}\) INFO - "
_QLIB_GENERAL_PTNN_LOG_PREFIX_RE = re.compile(
    _QLIB_INFO_LOG_PREFIX
    + r"qlib\.GeneralPTNN - \[(?:pytorch_general_nn|rdagent_general_ptnn)\.py:\d+\] - (?P<message>.*)$"
)
_QLIB_MULTI_FOLD_LOG_PREFIX_RE = re.compile(
    _QLIB_INFO_LOG_PREFIX + r"qlib\.multi_fold_eval - \[multi_fold_eval\.py:\d+\] - (?P<message>.*)$"
)


def _extract_training_log_summary(execute_qlib_log: str) -> str:
    matches = []
    for raw_line in execute_qlib_log.splitlines():
        line = raw_line.strip()
        fold_match = _QLIB_MULTI_FOLD_LOG_PREFIX_RE.fullmatch(line)
        marker = fold_match.group("message").strip() if fold_match else line
        if _MULTI_FOLD_RUN_PATTERN.fullmatch(marker):
            matches.append(marker)
            continue
        qlib_match = _QLIB_GENERAL_PTNN_LOG_PREFIX_RE.fullmatch(line)
        candidate = qlib_match.group("message").strip() if qlib_match else line
        if any(pattern.fullmatch(candidate) for pattern in _TRAINING_LOG_SUMMARY_PATTERNS):
            matches.append(candidate)
    return "\n".join(matches)


def _render_qrun_config(source: str, run_env: dict | None) -> dict:
    env = {key: str(value) for key, value in (run_env or {}).items()}
    return yaml.safe_load(Template(source).render({**os.environ, **env}))


def read_workspace_qrun_config(workspace: FBWorkspace, config_name: str, run_env: dict | None = None) -> dict:
    path = workspace.workspace_path / config_name
    source = path.read_text(encoding="utf-8") if path.exists() else getattr(workspace, "file_dict", {}).get(config_name)
    return _render_qrun_config(source, run_env) if source is not None else {}


def alpha158_loader_config(handler: dict) -> dict | None:
    loader = handler.get("data_loader", {})
    children = loader.get("kwargs", {}).get("dataloader_l", [loader])
    for child in children:
        if isinstance(child, dict) and child.get("class", "").rsplit(".", 1)[-1] in {"Alpha158DL", "Alpha158CoreDL"}:
            return child
    return None


def alpha158_base_feature_count(workspace: FBWorkspace, config_name: str, run_env: dict) -> int:
    from qlib.utils import init_instance_by_config

    config = read_workspace_qrun_config(workspace, config_name, run_env)
    dataset = config.get("task", {}).get("dataset", {})
    handler = dataset.get("kwargs", {}).get("handler", {})
    loader = alpha158_loader_config(handler.get("kwargs") or config.get("data_handler_config", {}))
    if loader is None and str(handler.get("class", "")).rsplit(".", 1)[-1] == "Alpha158":
        loader = {"class": "Alpha158DL"}
    if loader is None:
        return RD_AGENT_SETTINGS.initial_fator_library_size
    return len(init_instance_by_config(loader, default_module="qlib.contrib.data.loader").fields["feature"][1])


def _uses_multi_fold(config_path: Path, run_env: dict) -> bool:
    try:
        source = config_path.read_text(encoding="utf-8")
        if "multi_fold" not in source:
            return False
        config = _render_qrun_config(source, run_env)
        return isinstance(config, dict) and bool(config.get("multi_fold"))
    except (OSError, TemplateError, yaml.YAMLError):
        # Let qrun handle missing files and invalid legacy configuration.
        return False


class QlibFBWorkspace(FBWorkspace):
    def __init__(self, template_folder_path: Path, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.inject_code_from_folder(template_folder_path)

    def execute(
        self, qlib_config_name: str = "conf.yaml", run_env: dict | None = None, *args, **kwargs
    ) -> tuple[pd.Series | None, str]:
        if MODEL_COSTEER_SETTINGS.env_type == "docker":
            qtde = QTDockerEnv()
        elif MODEL_COSTEER_SETTINGS.env_type == "conda":
            qtde = QlibCondaEnv(conf=QlibCondaConf())
        else:
            logger.error(f"Unknown env_type: {MODEL_COSTEER_SETTINGS.env_type}")
            return None, "Unknown environment type"
        qtde.prepare()

        metrics_path = self.workspace_path / "qlib_res.csv"
        report_path = self.workspace_path / "ret.pkl"
        metrics_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
        # QLib records _QLIB_* environment variables as parameters on the actual run.
        execution_id = uuid4().hex
        env = {**(run_env or {}), "_QLIB_RDAGENT_EXECUTION_ID": execution_id}
        command = "qrun"
        run_kwargs = {}
        if _uses_multi_fold(self.workspace_path / qlib_config_name, env):
            command = "python -m rdagent.scenarios.qlib.experiment.multi_fold_eval"
            source = Path(__file__).resolve().parents[3]
            python_path = str(source.parent)
            if MODEL_COSTEER_SETTINGS.env_type == "docker":
                python_path = "/workspace/rdagent-source"
                run_kwargs["running_extra_volume"] = {
                    str(source): {"bind": f"{python_path}/rdagent", "mode": "ro"}
                }
            inherited_path = env.get("PYTHONPATH", os.environ.get("PYTHONPATH"))
            env["PYTHONPATH"] = ":".join(filter(None, (python_path, inherited_path)))
        result = qtde.run(
            local_path=str(self.workspace_path),
            entry=f"{command} {qlib_config_name}",
            env=env,
            **run_kwargs,
        )
        logger.log_object(result.stdout, tag="Qlib_execute_log")
        if result.exit_code != 0:
            return None, f"{command} exited with code {result.exit_code}:\n{result.stdout}"

        store = self.workspace_path.resolve() / "mlruns"
        try:
            client = MlflowClient(tracking_uri=store.as_uri())
            runs = client.search_runs(
                [exp.experiment_id for exp in client.search_experiments()],
                filter_string=f"params._QLIB_RDAGENT_EXECUTION_ID = '{execution_id}'",
                max_results=2,
            )
            if len(runs) != 1 or runs[0].info.status != "FINISHED":
                raise ValueError("Expected one completed QLib recorder for this invocation")
            run = runs[0]
            metrics = pd.Series(run.data.metrics)
            if metrics.empty:
                raise ValueError(f"Recorder {run.info.run_id} contains no metrics")
            # Read the mounted workspace path, including when qrun ran inside Docker.
            artifacts = store / run.info.experiment_id / run.info.run_id / "artifacts"
            report = pd.read_pickle(artifacts / "portfolio_analysis/report_normal_1day.pkl")
            report.to_pickle(report_path)
            metrics.to_csv(metrics_path)
            metrics = pd.read_csv(metrics_path, index_col=0).iloc[:, 0]
        except Exception as exc:
            report_path.unlink(missing_ok=True)
            metrics_path.unlink(missing_ok=True)
            return None, f"QLib result extraction failed: {exc}\n{result.stdout}"

        logger.log_object(report, tag="Quantitative Backtesting Chart")
        return metrics, _extract_training_log_summary(result.stdout)
