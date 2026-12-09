from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from jinja2 import TemplateError

from rdagent.components.runner import CachedRunner
from rdagent.core.exception import FactorEmptyError
from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.qlib.developer.utils import process_factor_data
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.experiment.model_experiment import QlibModelExperiment
from rdagent.scenarios.qlib.experiment.model_training import build_model_run_env, inject_model_training_adapter
from rdagent.scenarios.qlib.experiment.workspace import (
    alpha158_base_feature_count,
    alpha158_loader_config,
    read_workspace_qrun_config,
)

DIRNAME = Path(__file__).absolute().resolve().parent
DIRNAME_local = Path.cwd()

# class QlibFactorExpWorkspace:

#     def prepare():
#         # create a folder;
#         # copy template
#         # place data inside the folder `combined_factors`
#         #
#     def execute():
#         de = DockerEnv()
#         de.run(local_path=self.ws_path, entry="qrun conf_baseline.yaml")

# TODO: supporting multiprocessing and keep previous results

_MIN_COVERAGE = 0.50
_MIN_DISPERSION = 1e-12
_MAX_CORRELATION = 0.95


@lru_cache(maxsize=1)
def _alpha158_reference(
    init_config: str, market: str, start: str, end: str, loader_config: str | None = None
) -> pd.DataFrame:
    import qlib
    from qlib.utils import init_instance_by_config

    kwargs = yaml.safe_load(init_config)
    qlib.init(**{**kwargs, "expression_cache": None, "dataset_cache": None})
    loader = init_instance_by_config(
        yaml.safe_load(loader_config) if loader_config is not None else {"class": "Alpha158DL"},
        default_module="qlib.contrib.data.loader",
    )
    return loader.load(instruments=market, start_time=start, end_time=end)["feature"]


def _load_alpha158_reference(
    exp: QlibFactorExperiment, config_name: str = "conf_combined_factors.yaml", run_env: dict | None = None
) -> pd.DataFrame | None:
    workspace = exp.experiment_workspace
    try:
        config = read_workspace_qrun_config(workspace, config_name, run_env)
        if not config:
            return None
        data = config["data_handler_config"]
        loader = alpha158_loader_config(data)
        if loader is not None:
            # Hygiene only needs the raw feature group.
            kwargs = dict(loader.get("kwargs", {}))
            kwargs["config"] = {key: value for key, value in kwargs.get("config", {}).items() if key == "feature"}
            loader = {**loader, "kwargs": kwargs}
        qlib_init = config["qlib_init"]
        provider = getattr(workspace, "provider", None)
        if provider is not None:
            qlib_init["provider_uri"] = str(provider)
        return _alpha158_reference(
            yaml.safe_dump(qlib_init, sort_keys=True),
            data.get("instruments") or config["market"],
            str(data["start_time"]),
            str(data["end_time"]),
            *([yaml.safe_dump(loader, sort_keys=True)] if loader is not None else []),
        )
    except (ImportError, OSError, KeyError, RuntimeError, TypeError, ValueError, TemplateError, yaml.YAMLError) as exc:
        logger.warning(f"Alpha158 reference unavailable: {exc}")
        return None


def _center_finite(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    values = np.where(finite, values, 0.0)
    # Scale before subtracting means so large finite inputs cannot overflow.
    scale = np.abs(values).max(axis=0)
    values /= np.where(scale > 0, scale, 1.0)
    mean = values.sum(axis=0) / np.maximum(finite.sum(axis=0), 1)
    return np.where(finite, values - mean, 0.0), finite.astype(float)


def _daily_mean_abs_corr(candidates: pd.DataFrame, library: pd.DataFrame) -> np.ndarray:
    """Average pairwise-complete cross-sectional Pearson magnitudes across dates."""
    new = candidates.to_numpy(dtype=float, na_value=np.nan)
    refs = library.to_numpy(dtype=float, na_value=np.nan)
    shape = (new.shape[1], refs.shape[1])
    total = np.zeros(shape)
    days = np.zeros(shape, dtype=int)
    for rows in candidates.groupby(level="datetime", sort=False).indices.values():
        if len(rows) < 2:
            continue
        x, x_finite = _center_finite(new[rows])
        y, y_finite = _center_finite(refs[rows])
        pairs = x_finite.T @ y_finite
        count = np.maximum(pairs, 1)
        sx, sy = x.T @ y_finite, x_finite.T @ y
        sxx, syy = (x**2).T @ y_finite, x_finite.T @ (y**2)
        vx, vy = sxx - sx**2 / count, syy - sy**2 / count
        eps = np.finfo(float).eps
        valid = (pairs >= 2) & (vx > eps * sxx) & (vy > eps * syy)
        cov = x.T @ y - sx * sy / count
        denom = np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
        corr = np.divide(np.abs(cov), denom, out=np.zeros(shape), where=valid & (denom > 0))
        total += corr.clip(0, 1)
        days += valid & (denom > 0)
    return np.divide(total, days, out=np.full(shape, np.nan), where=days > 0)


def _normalize_factor_index(frame: pd.DataFrame) -> pd.DataFrame:
    levels = ["datetime", "instrument"]
    return frame if frame.index.names == levels else frame.reorder_levels(levels)


def _filter_new_factors(
    new: pd.DataFrame, sota: pd.DataFrame | None, alpha158: pd.DataFrame | None
) -> tuple[pd.DataFrame, dict[str, str]]:
    new = _normalize_factor_index(new)
    references = [_normalize_factor_index(frame) for frame in (alpha158, sota) if frame is not None and not frame.empty]
    index = references[0].index if references else new.index
    numeric = new.reindex(index).astype(float)
    finite = numeric.where(np.isfinite(numeric))
    coverage = finite.notna().mean()
    disp = (
        finite.std()
        if index.get_level_values("instrument").nunique() == 1
        else finite.groupby(level="datetime", sort=False).std().max()
    )
    contains_inf = np.isinf(numeric.to_numpy()).any(axis=0)
    rejected = {}
    for i, name in enumerate(new.columns):
        if contains_inf[i]:
            rejected[name] = "contains non-finite inf"
        elif coverage[name] < _MIN_COVERAGE:
            rejected[name] = f"coverage {coverage[name]:.2f} < {_MIN_COVERAGE:.2f}"
        elif not disp[name] > _MIN_DISPERSION:
            rejected[name] = "constant cross-section"

    candidates = numeric.drop(columns=rejected)
    if candidates.empty:
        return new.iloc[:, :0], rejected
    library = pd.concat([ref.reindex(index) for ref in references] + [candidates], axis=1, copy=False)
    correlations = _daily_mean_abs_corr(candidates, library)
    reference_count = library.shape[1] - candidates.shape[1]
    retained = []
    comparison_columns = list(range(reference_count))
    for i, name in enumerate(candidates.columns):
        matches = [j for j in comparison_columns if correlations[i, j] >= _MAX_CORRELATION]
        if matches:
            j = max(matches, key=lambda match: correlations[i, match])
            rejected[name] = f"|corr|={correlations[i, j]:.2f} >= {_MAX_CORRELATION:.2f} with {library.columns[j]}"
        else:
            retained.append(name)
            comparison_columns.append(reference_count + i)
    return new.loc[:, retained], rejected


class QlibFactorRunner(CachedRunner[QlibFactorExperiment]):
    """
    Docker run
    Everything in a folder
    - config.yaml
    - price-volume data dumper
    - `data.py` + Adaptor to Factor implementation
    - results in `mlflow`
    """

    def calculate_information_coefficient(
        self, concat_feature: pd.DataFrame, SOTA_feature_column_size: int, new_feature_columns_size: int
    ) -> pd.DataFrame:
        res = pd.Series(index=range(SOTA_feature_column_size * new_feature_columns_size))
        for col1 in range(SOTA_feature_column_size):
            for col2 in range(SOTA_feature_column_size, SOTA_feature_column_size + new_feature_columns_size):
                res.loc[col1 * new_feature_columns_size + col2 - SOTA_feature_column_size] = concat_feature.iloc[
                    :, col1
                ].corr(concat_feature.iloc[:, col2])
        return res

    def deduplicate_new_factors(self, SOTA_feature: pd.DataFrame, new_feature: pd.DataFrame) -> pd.DataFrame:
        # calculate the IC between each column of SOTA_feature and new_feature
        # if the IC is larger than a threshold, remove the new_feature column
        # return the new_feature

        concat_feature = pd.concat([SOTA_feature, new_feature], axis=1)
        IC_max = (
            concat_feature.groupby("datetime")
            .apply(
                lambda x: self.calculate_information_coefficient(x, SOTA_feature.shape[1], new_feature.shape[1])
            )
            .mean()
        )
        IC_max.index = pd.MultiIndex.from_product([range(SOTA_feature.shape[1]), range(new_feature.shape[1])])
        IC_max = IC_max.unstack().max(axis=0)
        return new_feature.iloc[:, IC_max[IC_max.isna() | (IC_max < 0.99)].index]

    @staticmethod
    def _remove_deduplicated_factor_state(
        exp: QlibFactorExperiment, deduplicated_factor_names: set[str]
    ) -> None:
        if not deduplicated_factor_names:
            return

        removed_indices = {
            index
            for index, task in enumerate(exp.sub_tasks)
            if task.factor_name in deduplicated_factor_names
        }
        if not removed_indices:
            return
        retained_indices = [
            index
            for index in range(len(exp.sub_tasks))
            if index not in removed_indices
        ]
        exp.sub_tasks = [exp.sub_tasks[index] for index in retained_indices]
        exp.sub_workspace_list = [exp.sub_workspace_list[index] for index in retained_indices]
        exp.prop_dev_feedback.feedback_list = [
            exp.prop_dev_feedback.feedback_list[index] for index in retained_indices
        ]
        logger.info(f"Removed pre-fit rejected factors from experiment state: {sorted(deduplicated_factor_names)}")

    def develop(self, exp: QlibFactorExperiment) -> QlibFactorExperiment:
        """
        Generate the experiment by processing and combining factor data,
        then passing the combined data to Docker for backtest results.
        """
        if exp.based_experiments and exp.based_experiments[-1].result is None:
            logger.info(f"Baseline experiment execution ...")
            exp.based_experiments[-1] = self.develop(exp.based_experiments[-1])

        if exp.based_experiments:
            SOTA_factor = None
            # Filter and retain only QlibFactorExperiment instances
            sota_factor_experiments_list = [
                base_exp
                for base_exp in exp.based_experiments
                if isinstance(base_exp, QlibFactorExperiment) and base_exp.sub_tasks
            ]
            if sota_factor_experiments_list:
                logger.info(f"SOTA factor processing ...")
                SOTA_factor = _normalize_factor_index(process_factor_data(sota_factor_experiments_list))

            logger.info(f"New factor processing ...")
            # Process the new factors data
            new_factors = process_factor_data(exp, update_candidate_feedback=True)

            if new_factors.empty:
                raise FactorEmptyError("Factors failed to run on the full sample, this round of experiment failed.")

            sota_model_exp = next(
                (base_exp for base_exp in reversed(exp.based_experiments) if isinstance(base_exp, QlibModelExperiment)),
                None,
            )
            config_name = "conf_combined_factors.yaml"
            run_env = None
            if sota_model_exp is not None:
                config_name = "conf_combined_factors_sota_model.yaml"
                sota_task = sota_model_exp.sub_tasks[0]
                run_env = build_model_run_env(sota_task.training_hyperparameters, sota_task.model_type)

            alpha158 = _load_alpha158_reference(exp, config_name, run_env)
            new_factors, rejected = _filter_new_factors(new_factors, SOTA_factor, alpha158)
            self._remove_deduplicated_factor_state(exp, set(rejected))
            if rejected:
                reasons = ", ".join(f"{name}: {reason}" for name, reason in rejected.items())
                logger.info(f"Pre-fit factor rejections: {reasons}")
                if new_factors.empty:
                    raise FactorEmptyError(f"All new factors failed pre-fit hygiene: {reasons}")

            # Combine the SOTA factor and new factors if SOTA factor exists
            if SOTA_factor is not None and not SOTA_factor.empty:
                combined_factors = pd.concat([SOTA_factor, new_factors], axis=1)
            else:
                combined_factors = new_factors

            # Sort and nest the combined factors under 'feature'
            combined_factors = combined_factors.sort_index()
            combined_factors = combined_factors.loc[:, ~combined_factors.columns.duplicated(keep="last")]
            new_columns = pd.MultiIndex.from_product([["feature"], combined_factors.columns])
            combined_factors.columns = new_columns
            logger.info(f"Factor data processing completed.")

            # Due to the rdagent and qlib docker image in the numpy version of the difference,
            # the `combined_factors_df.pkl` file could not be loaded correctly in qlib dokcer,
            # so we changed the file type of `combined_factors_df` from pkl to parquet.
            target_path = exp.experiment_workspace.workspace_path / "combined_factors_df.parquet"

            # Save the combined factors to the workspace
            combined_factors.to_parquet(target_path, engine="pyarrow")

            logger.info(f"Experiment execution ...")
            if sota_model_exp is not None:
                exp.experiment_workspace.inject_files(
                    **{"model.py": sota_model_exp.sub_workspace_list[0].file_dict["model.py"]}
                )
                inject_model_training_adapter(exp.experiment_workspace)
                base_count = alpha158_base_feature_count(exp.experiment_workspace, config_name, run_env)
                run_env["num_features"] = str(base_count + len(combined_factors.columns))
                result, stdout = exp.experiment_workspace.execute(qlib_config_name=config_name, run_env=run_env)
            else:
                result, stdout = exp.experiment_workspace.execute(qlib_config_name=config_name)
        else:
            logger.info(f"Experiment execution ...")
            result, stdout = exp.experiment_workspace.execute(qlib_config_name="conf_baseline.yaml")

        if result is None:
            logger.error(f"Failed to run this experiment, because {stdout}")
            raise FactorEmptyError(f"Failed to run this experiment, because {stdout}")

        exp.result = result
        exp.stdout = stdout

        return exp
