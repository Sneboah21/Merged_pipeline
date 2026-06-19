from __future__ import annotations

from runtime.env_client import FakeEnvClient
from runtime.kubegraph import KubeGraph
from runtime.loop import AOIRuntimeLoop
from runtime.pathways.router import MetaCognitiveController


class SequenceLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, **kwargs) -> str:
        self.prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return (
            '{"summary":"done","action":"Submit","instruction":"submit",'
            '"confidence":0.9,"root_cause":"confirmed","components":["api"]}'
        )


class RecordingGraph(KubeGraph):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def chains(self, **kwargs):
        self.calls.append(kwargs)
        return [{"display_path": ["pod/default/api", "deployment/default/api"]}]


def test_loop_compresses_probe_output_then_submits_on_analytical_path():
    llm = SequenceLLM(
        [
            (
                '{"summary":"need pod state","action":"Probe",'
                '"target_namespace":"default",'
                '"instruction":"kubectl get pods -n default",'
                '"confidence":0.4}'
            ),
            (
                '{"summary":"root cause supported","action":"Submit",'
                '"instruction":"submit diagnosis","confidence":0.93,'
                '"root_cause":"api pod crashloop","components":["api"]}'
            ),
        ]
    )
    graph = RecordingGraph()
    env = FakeEnvClient(
        responses={
            "kubectl get pods -n default": {
                "stdout": "api-0 CrashLoopBackOff restarts=6",
                "stderr": "",
                "exit_code": 0,
                "rejected": False,
            }
        }
    )

    trajectory = AOIRuntimeLoop(
        epmn=None,
        kubegraph=graph,
        env=env,
        llm=llm,
        router=MetaCognitiveController(tau_init=0.75),
        max_iters=3,
    ).run(
        {
            "problem_id": "p1",
            "namespace": "default",
            "symptoms": ["api unavailable"],
        }
    )

    assert len(graph.calls) == 2
    assert len(trajectory.steps) == 1
    assert trajectory.steps[0].type == "probe"
    assert trajectory.steps[0].raw["agent"] == "probe"
    assert "CrashLoopBackOff" in trajectory.steps[0].compressed
    assert trajectory.submission["root_cause"] == "api pod crashloop"
    assert not trajectory.timed_out
    assert "Previous compressed context C:" in llm.prompts[1]
    assert "CrashLoopBackOff" in llm.prompts[1]


def test_loop_returns_timeout_trajectory_when_no_submit_occurs():
    llm = SequenceLLM(
        [
            (
                '{"summary":"need evidence","action":"Probe",'
                '"target_namespace":"default",'
                '"instruction":"kubectl get pods -n default",'
                '"confidence":0.2}'
            )
        ]
    )

    trajectory = AOIRuntimeLoop(
        epmn=None,
        kubegraph=RecordingGraph(),
        env=FakeEnvClient(),
        llm=llm,
        max_iters=1,
    ).run({"problem_id": "p-timeout", "namespace": "default"})

    assert trajectory.timed_out
    assert trajectory.submission["root_cause"] == "timeout"
    assert trajectory.submission["instruction"] == "submit(timeout)"
