import json
import random
from typing import Tuple

from rdagent.app.qlib_rd_loop.conf import QUANT_PROP_SETTING
from rdagent.components.proposal import FactorAndModelHypothesisGen
from rdagent.core.proposal import Hypothesis, Scenario, Trace
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.proposal.bandit import (
    EnvController,
    Metrics,
    extract_metrics_from_experiment,
)
from rdagent.scenarios.qlib.proposal.factor_proposal import promoted_factor_names
from rdagent.utils.agent.tpl import T


class QuantTrace(Trace):
    def __init__(self, scen: Scenario) -> None:
        super().__init__(scen)
        # Initialize the controller with default weights
        self.controller = EnvController()


def _current_strategy_metrics(history: list[Trace.NodeType]) -> Metrics | None:
    for experiment, feedback in reversed(history):
        if getattr(feedback, "decision", False) and getattr(feedback, "exception", None) is None:
            if metrics := extract_metrics_from_experiment(experiment):
                return metrics

    for experiment, _ in history:
        for baseline in getattr(experiment, "based_experiments", []) or []:
            if metrics := extract_metrics_from_experiment(baseline):
                return metrics
    return None


def _record_bandit_experiment(controller: EnvController, history: list[Trace.NodeType], index: int) -> bool:
    experiment, feedback = history[index]
    if getattr(feedback, "exception", None) is not None:
        return False

    outcome = extract_metrics_from_experiment(experiment)
    if outcome is None:
        return False

    action = getattr(getattr(experiment, "hypothesis", None), "action", None)
    if action not in {"factor", "model"}:
        return False

    context = None
    if action == "factor":
        for baseline in reversed(getattr(experiment, "based_experiments", []) or []):
            if context := extract_metrics_from_experiment(baseline):
                break
    if context is None:
        context = _current_strategy_metrics(history[:index])

    if context is None:
        return False

    controller.record_improvement(context, outcome, action)
    return True


class QlibQuantHypothesis(Hypothesis):
    def __init__(
        self,
        hypothesis: str,
        reason: str,
        concise_reason: str,
        concise_observation: str,
        concise_justification: str,
        concise_knowledge: str,
        action: str,
        external_knowledge_refs: list[str] | None = None,
    ) -> None:
        super().__init__(
            hypothesis, reason, concise_reason, concise_observation, concise_justification, concise_knowledge
        )
        self.action = action
        self.external_knowledge_refs = external_knowledge_refs or []

    def __str__(self) -> str:
        return f"""Chosen Action: {self.action}
Hypothesis: {self.hypothesis}
Reason: {self.reason}
"""


class QlibQuantHypothesisGen(FactorAndModelHypothesisGen):
    def __init__(self, scen: Scenario) -> Tuple[dict, bool]:
        super().__init__(scen)

    def prepare_context(self, trace: Trace) -> Tuple[dict, bool]:
        action_selection = (QUANT_PROP_SETTING.action_selection or "bandit").strip().lower()

        # ========= Bandit ==========
        if action_selection == "bandit":
            if len(trace.hist) > 0:
                _record_bandit_experiment(trace.controller, trace.hist, len(trace.hist) - 1)
                current_metrics = _current_strategy_metrics(trace.hist)
                action = trace.controller.decide(current_metrics) if current_metrics is not None else "factor"
            else:
                action = "factor"
        # ========= LLM ==========
        elif action_selection == "llm":
            hypothesis_and_feedback = (
                T("scenarios.qlib.prompts:quant_hypothesis_and_feedback").r(
                    trace=trace, detailed_experiment=trace.hist[-1][0]
                )
                if len(trace.hist) > 0
                else "No previous hypothesis and feedback available since it's the first round."
            )

            last_hypothesis_and_feedback = (
                T("scenarios.qlib.prompts:last_hypothesis_and_feedback").r(
                    experiment=trace.hist[-1][0], feedback=trace.hist[-1][1], compact_factor_tasks=True
                )
                if len(trace.hist) > 0
                else "No previous hypothesis and feedback available since it's the first round."
            )

            system_prompt = T("scenarios.qlib.prompts:action_gen.system").r()
            user_prompt = T("scenarios.qlib.prompts:action_gen.user").r(
                hypothesis_and_feedback=hypothesis_and_feedback,
                last_hypothesis_and_feedback=last_hypothesis_and_feedback,
            )
            resp = APIBackend().build_messages_and_create_chat_completion(user_prompt, system_prompt, json_mode=True)

            action = json.loads(resp).get("action", "factor")
        # ========= random ==========
        elif action_selection == "random":
            action = random.choice(["factor", "model"])
        elif action_selection in {"factor", "model"}:
            action = action_selection
        else:
            raise ValueError(
                f"Unsupported action_selection {action_selection!r}. "
                "Supported strategies are 'bandit', 'llm', 'random', 'factor', and 'model'."
            )
        self.targets = action

        qaunt_rag = None
        if action == "factor":
            if len(trace.hist) < 6:
                qaunt_rag = "Try the easiest and fastest factors to experiment with from various perspectives first."
            else:
                qaunt_rag = (
                    "Prioritize orthogonal factors that address weaknesses noted in prior feedback "
                    "(such as top-k selection, risk-neutralized ranking, or weak regimes). "
                    "Do not duplicate factors already in the base or SOTA library."
                )
            trailing_rejects = 0
            for experiment, feedback in reversed(trace.hist):
                if experiment.hypothesis.action != "factor":
                    continue
                if feedback.decision is True:
                    break
                trailing_rejects += 1
            if trailing_rejects >= 3:
                qaunt_rag = (
                    f"{qaunt_rag} The last {trailing_rejects} factor trials did not beat SOTA; "
                    "if recent attempts stay in the same factor family or data modality, override the latest "
                    "local refinement and pivot to a distinct economic mechanism or underused dataset."
                )
        elif action == "model":
            qaunt_rag = "1. In Quantitative Finance, market data could be time-series, and GRU model/LSTM model are suitable for them. Do not generate GNN model as for now.\n2. Estimate the train/validation sample size from the configured market, daily frequency, and train/valid date windows. The estimate only needs to be order-of-magnitude accurate. Use it to choose conservative model capacity, batch size, and epochs; avoid oversized neural architectures. If you believe that the previous model itself is good but the training hyperparameters or model hyperparameters are not optimal, you can return the same model and adjust these parameters instead.\n"

        last_experiment = None
        last_hypothesis_and_feedback = None
        for experiment, feedback in reversed(trace.hist):
            if experiment.hypothesis.action == action:
                last_experiment = experiment
                last_hypothesis_and_feedback = T("scenarios.qlib.prompts:last_hypothesis_and_feedback").r(
                    experiment=experiment,
                    feedback=feedback,
                    compact_factor_tasks=True,
                    include_training_log=(action != "factor"),
                )
                break

        if len(trace.hist) == 0:
            hypothesis_and_feedback = "No previous hypothesis and feedback available since it's the first round."
        else:
            specific_trace = Trace(trace.scen)
            if action == "factor":
                # all factor experiments and the SOTA model experiment
                model_inserted = False
                for i in range(len(trace.hist) - 1, -1, -1):  # Reverse iteration
                    if trace.hist[i][0].hypothesis.action == "factor":
                        specific_trace.hist.insert(0, trace.hist[i])
                    elif (
                        trace.hist[i][0].hypothesis.action == "model"
                        and trace.hist[i][1].decision is True
                        and model_inserted == False
                    ):
                        specific_trace.hist.insert(0, trace.hist[i])
                        model_inserted = True
            elif action == "model":
                # all model experiments and all SOTA factor experiments
                for i in range(len(trace.hist) - 1, -1, -1):  # Reverse iteration
                    if trace.hist[i][0].hypothesis.action == "model":
                        specific_trace.hist.insert(0, trace.hist[i])
                    elif trace.hist[i][0].hypothesis.action == "factor" and trace.hist[i][1].decision is True:
                        specific_trace.hist.insert(0, trace.hist[i])
            if len(specific_trace.hist) > 0:
                hypothesis_and_feedback = T("scenarios.qlib.prompts:quant_hypothesis_and_feedback").r(
                    trace=specific_trace,
                    detailed_experiment=last_experiment,
                )
            else:
                hypothesis_and_feedback = "No previous hypothesis and feedback available."

        sota_hypothesis_and_feedback = None
        if action == "factor":
            promoted_factors = promoted_factor_names(trace)
            latest_sota_pair = next(
                (
                    (experiment, feedback)
                    for experiment, feedback in reversed(trace.hist)
                    if experiment.hypothesis.action == "factor" and feedback.decision is True
                ),
                None,
            )
            if latest_sota_pair is not None:
                sota_exp, sota_fb = latest_sota_pair
                sota_hypothesis_and_feedback = T("scenarios.qlib.prompts:factor_sota_summary").r(
                    promoted_factors=promoted_factors,
                    experiment=sota_exp,
                    feedback=sota_fb,
                    is_latest_experiment=(sota_exp is last_experiment),
                )
        elif action == "model":
            for i in range(len(trace.hist) - 1, -1, -1):
                if trace.hist[i][0].hypothesis.action == "model" and trace.hist[i][1].decision is True:
                    sota_hypothesis_and_feedback = (
                        "The latest trial above is also the current SOTA model."
                        if trace.hist[i][0] is last_experiment
                        else T("scenarios.qlib.prompts:sota_hypothesis_and_feedback").r(
                            experiment=trace.hist[i][0], feedback=trace.hist[i][1]
                        )
                    )
                    break

        context_dict = {
            "hypothesis_and_feedback": hypothesis_and_feedback,
            "last_hypothesis_and_feedback": last_hypothesis_and_feedback,
            "SOTA_hypothesis_and_feedback": sota_hypothesis_and_feedback,
            "RAG": qaunt_rag,
            "hypothesis_output_format": T(
                "scenarios.qlib.prompts:hypothesis_output_format_with_action"
            ).r(include_external_knowledge_ref=False),
            "hypothesis_output_format_with_external_knowledge": T(
                "scenarios.qlib.prompts:hypothesis_output_format_with_action"
            ).r(include_external_knowledge_ref=True),
            "hypothesis_specification": (
                T("scenarios.qlib.prompts:factor_hypothesis_specification").r()
                if action == "factor"
                else T("scenarios.qlib.prompts:model_hypothesis_specification").r()
            ),
        }
        return context_dict, True

    def convert_response(self, response: str) -> Hypothesis:
        response_dict = json.loads(response)
        selected_action = (
            self.targets if self.targets in {"factor", "model"} else response_dict.get("action")
        )
        raw_external_knowledge_ref = response_dict.get("external_knowledge_ref", "")
        external_knowledge_ref = (
            raw_external_knowledge_ref.strip()
            if isinstance(raw_external_knowledge_ref, str)
            else ""
        )
        hypothesis = QlibQuantHypothesis(
            hypothesis=response_dict.get("hypothesis"),
            reason=response_dict.get("reason"),
            concise_reason=response_dict.get("concise_reason"),
            concise_observation=response_dict.get("concise_observation"),
            concise_justification=response_dict.get("concise_justification"),
            concise_knowledge=response_dict.get("concise_knowledge"),
            action=selected_action,
            external_knowledge_refs=[external_knowledge_ref] if external_knowledge_ref else [],
        )
        return hypothesis
