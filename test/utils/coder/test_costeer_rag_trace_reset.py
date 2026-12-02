from types import SimpleNamespace

from rdagent.components.coder.CoSTEER import CoSTEER
from rdagent.components.coder.CoSTEER.evaluators import CoSTEERMultiFeedback, CoSTEERSingleFeedback
from rdagent.components.coder.CoSTEER.evolvable_subjects import EvolvingItem
from rdagent.core.experiment import Experiment, FBWorkspace, Task


class _DummyTask(Task):
    def get_task_information(self) -> str:
        return f"task:{self.name}"


class _DummyWorkspace(FBWorkspace):
    pass


class _DummyExperiment(Experiment):
    def __init__(self, name: str) -> None:
        super().__init__(sub_tasks=[_DummyTask(name=name)])
        self.sub_workspace_list = [_DummyWorkspace()]
        self.experiment_workspace = _DummyWorkspace()


class _DummyStrategy:
    def evolve(self, *, evo, evolving_trace, queried_knowledge, **kwargs):
        return evo


class _DummyEvaluator:
    def evaluate(self, eo, queried_knowledge=None):
        fb = CoSTEERSingleFeedback(
            execution="ok",
            return_checking="ok",
            code="ok",
            final_decision=True,
        )
        return CoSTEERMultiFeedback([fb])


class _TrackingRAG:
    def __init__(self) -> None:
        self.current_generated_trace_count = 0
        self.recorded_tasks: list[str] = []

    def query(self, evo, evolving_trace):
        return SimpleNamespace(success_task_to_knowledge_dict={}, failed_task_info_set=set())

    def load_dumped_knowledge_base(self) -> None:
        pass

    def dump_knowledge_base(self) -> None:
        pass

    def generate_knowledge(self, evolving_trace) -> None:
        if len(evolving_trace) == self.current_generated_trace_count:
            return None
        for idx in range(self.current_generated_trace_count, len(evolving_trace)):
            step = evolving_trace[idx]
            for task in step.evolvable_subjects.sub_tasks:
                self.recorded_tasks.append(task.name)
        self.current_generated_trace_count = len(evolving_trace)


def test_costeer_develop_resets_rag_trace_count_across_calls() -> None:
    rag = _TrackingRAG()
    coder = CoSTEER.__new__(CoSTEER)
    coder.settings = SimpleNamespace(enable_filelock=False, filelock_path=None)
    coder.max_loop = 3
    coder.evolving_strategy = _DummyStrategy()
    coder.evaluator = _DummyEvaluator()
    coder.rag = rag
    coder.with_knowledge = True
    coder.knowledge_self_gen = True

    coder.develop(_DummyExperiment("FactorA"))
    assert rag.current_generated_trace_count == 1
    assert rag.recorded_tasks == ["FactorA"]

    # Second single-step develop() call reusing the same rag must not skip evo_loop_0.
    coder.develop(_DummyExperiment("FactorB"))
    assert rag.current_generated_trace_count == 1
    assert rag.recorded_tasks == ["FactorA", "FactorB"]
