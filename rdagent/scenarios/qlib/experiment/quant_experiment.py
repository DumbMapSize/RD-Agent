from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

# Factor
from rdagent.components.coder.factor_coder.config import get_factor_env
from rdagent.components.coder.factor_coder.factor import (
    FactorExperiment,
    FactorFBWorkspace,
    FactorTask,
)

# Model
from rdagent.components.coder.model_coder.conf import get_model_env
from rdagent.components.coder.model_coder.model import (
    ModelExperiment,
    ModelFBWorkspace,
    ModelTask,
)
from rdagent.core.experiment import Task
from rdagent.core.scenario import Scenario
from rdagent.scenarios.qlib.experiment.utils import get_data_folder_intro
from rdagent.scenarios.qlib.experiment.workspace import QlibFBWorkspace
from rdagent.scenarios.shared.get_runtime_info import get_runtime_environment_by_env
from rdagent.utils.agent.tpl import T


class QlibFactorExperiment(FactorExperiment[FactorTask, QlibFBWorkspace, FactorFBWorkspace]):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.experiment_workspace = QlibFBWorkspace(template_folder_path=Path(__file__).parent / "factor_template")


class QlibModelExperiment(ModelExperiment[ModelTask, QlibFBWorkspace, ModelFBWorkspace]):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.experiment_workspace = QlibFBWorkspace(template_folder_path=Path(__file__).parent / "model_template")


class QlibQuantScenario(Scenario):
    def __init__(self) -> None:
        super().__init__()
        self.refresh_source_data()

        self._rich_style_description = deepcopy(T(".prompts:qlib_factor_rich_style_description").r())
        self._experiment_setting = deepcopy(T(".prompts:qlib_factor_experiment_setting").r())

    def background(self, tag=None) -> str:
        assert tag in [None, "factor", "model"]

        def render(action: str, runtime: str) -> str:
            prefix = (
                f"This time, I need your help with the research and development of the {action}. "
                f"The background of the {action} scenario is as follows:\n"
            )
            return prefix + T(f".prompts:qlib_{action}_background").r(runtime_environment=runtime)

        if tag is not None:
            return render(tag, self.get_runtime_environment(tag=tag))
        factor = self.get_runtime_environment(tag="factor")
        model = self.get_runtime_environment(tag="model")
        quant_background = "The background of the scenario is as follows:\n" + T(".prompts:qlib_quant_background").r(
            runtime_environment=self._combined_runtime(factor, model),
        )
        return "\n".join([quant_background, render("factor", factor), render("model", model)])

    def refresh_source_data(self) -> None:
        self._source_data = deepcopy(get_data_folder_intro())

    def get_source_data_desc(self) -> str:
        return self._source_data

    @staticmethod
    def describe_factor_output(df: pd.DataFrame, factor_name: str) -> str:
        """Report debug output evidence, not a verdict on factor validity."""
        if not isinstance(df, pd.DataFrame):
            return f"Expected a DataFrame, got {type(df).__name__}."
        details = [f"Debug output: {len(df)} rows, {len(df.columns)} columns."]
        if list(df.index.names) != ["datetime", "instrument"]:
            details.append(f"Expected index (datetime, instrument), got {df.index.names}.")
        else:
            dates = pd.to_datetime(df.index.get_level_values("datetime"), errors="coerce")
            details.append(f"Dates: {dates.min()} to {dates.max()}, {dates.nunique()} distinct.")
            if dates.hasnans:
                details.append("Missing or invalid dates.")
        if not df.index.is_unique:
            details.append("Duplicate index rows.")
        if list(df.columns) != [factor_name]:
            details.append(f"Expected only column {factor_name!r}, got {list(df.columns[:5])!r}.")
        if len(df.columns) == 1:
            values = df.iloc[:, 0]
            details.append(f"Dtype: {values.dtype}.")
            if not pd.api.types.is_numeric_dtype(values):
                details.append("Expected numeric factor values.")
            elif len(values):
                finite = np.isfinite(values).sum()
                details.append(f"Finite values: {finite}/{len(values)}, missing: {values.isna().mean():.2%}.")
        return " ".join(details)

    def output_format(self, tag=None) -> str:
        assert tag in [None, "factor", "model"]
        factor_output_format = (
            "The factor code should output the following format:\n" + T(".prompts:qlib_factor_output_format").r()
        )
        model_output_format = (
            "The model code should output the following format:\n" + T(".prompts:qlib_model_output_format").r()
        )

        if tag is None:
            return factor_output_format + "\n" + model_output_format
        elif tag == "factor":
            return factor_output_format
        else:
            return model_output_format

    def model_review_interface(self) -> str:
        # The execution harness, not model.py, handles output serialization.
        return self.interface("model")

    def interface(self, tag=None) -> str:
        assert tag in [None, "factor", "model"]
        factor_interface = (
            "The factor code should be written in the following interface:\n" + T(".prompts:qlib_factor_interface").r()
        )
        model_interface = (
            "The model code should be written in the following interface:\n" + T(".prompts:qlib_model_interface").r()
        )

        if tag is None:
            return factor_interface + "\n" + model_interface
        elif tag == "factor":
            return factor_interface
        else:
            return model_interface

    def simulator(self, tag=None) -> str:
        assert tag in [None, "factor", "model"]
        factor_simulator = "The factor code will be sent to the simulator:\n" + T(".prompts:qlib_factor_simulator").r()
        model_simulator = "The model code will be sent to the simulator:\n" + T(".prompts:qlib_model_simulator").r()

        if tag is None:
            return factor_simulator + "\n" + model_simulator
        elif tag == "factor":
            return factor_simulator
        else:
            return model_simulator

    @property
    def rich_style_description(self) -> str:
        return self._rich_style_description

    @property
    def experiment_setting(self) -> str:
        return self._experiment_setting

    def get_scenario_all_desc(
        self,
        task: Task | None = None,
        filtered_tag: str | None = None,
        simple_background: bool | None = None,
        action: str | None = None,
    ) -> str:
        def common_description(action: str | None = None) -> str:
            return f"""\n------Background of the scenario------
{self.background(action)}
------The source dataset you can use------
{self.get_source_data_desc()}
"""

        # TODO: There are still some issues with handling source_data here
        def source_data() -> str:
            return f"""
------The source data you can use------
{self.get_source_data_desc()}
"""

        def interface(tag: str | None) -> str:
            return f"""
------The interface you should follow to write the runnable code------
{self.interface(tag)}
"""

        def output(tag: str | None) -> str:
            return f"""
------The output of your code should be in the format------
{self.output_format(tag)}
"""

        def simulator(tag: str | None) -> str:
            return f"""
------The simulator user can use to test your solution------
{self.simulator(tag)}
"""

        if simple_background:
            return common_description()
        elif filtered_tag == "hypothesis_and_experiment" or filtered_tag == "feedback":
            return common_description() + simulator(None)
        elif filtered_tag == "feature":
            return common_description("factor") + interface("factor") + output("factor") + simulator("factor")
        elif filtered_tag in {"factor", "factors"} or action == "factor":
            return common_description("factor") + simulator("factor")
        elif filtered_tag == "model" or filtered_tag == "model tuning" or action == "model":
            return common_description("model") + interface("model") + output("model") + simulator("model")

    @staticmethod
    def _combined_runtime(factor: str, model: str) -> str:
        return f"=== [Environment to generate the factors] ===\n{factor.strip()}\n\n=== [Environment to train the models] ===\n{model.strip()}"

    def get_runtime_environment(self, tag: str = None) -> str:
        assert tag in [None, "factor", "model"]
        if tag == "factor":
            return get_runtime_environment_by_env(env=get_factor_env())
        if tag == "model":
            return get_runtime_environment_by_env(env=get_model_env())
        return self._combined_runtime(self.get_runtime_environment("factor"), self.get_runtime_environment("model"))
