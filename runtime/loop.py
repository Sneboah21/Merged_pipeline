"""AOI runtime loop for one incident.

This module is the algorithm-facing orchestration layer. It wires symptom
encoding, EPMN retrieval, confidence routing, optional KubeGraph reasoning,
Observer decisions, Probe/Executor execution, compression, history updates,
submission and timeout handling into one AOI trajectory.
"""

from __future__ import annotations

import re
import time
from typing import Any, TYPE_CHECKING

import numpy as np

from .compressor import Compressor
from .env_client import EnvClient
from .executor import Executor
from .kubegraph import KubeGraph
from .llm_client import LLMClient, StubLLMClient
from .observer import (
    DiagnosisTrajectory,
    MemoryAugmentedObserver,
    TrajectoryStep,
)
from .pathways.router import MetaCognitiveController
from .probe import Probe

if TYPE_CHECKING:
    from .memory.epmn import EPMN


class AOIRuntimeLoop:
    """Run Algorithm 1 for a single online incident.

    The Observer receives only AOI-safe context:
    compressed short-term context ``C_prev``, long-term summaries ``H``,
    retrieved EPMN memory ``M*`` and analytical-path KubeGraph chains.
    Raw Probe/Executor output is stored in the trajectory and passed only to
    the Compressor.
    """

    def __init__(
        self,
        *,
        epmn: "EPMN | None",
        kubegraph: KubeGraph,
        env: EnvClient,
        llm: LLMClient | None = None,
        router: MetaCognitiveController | None = None,
        max_iters: int = 15,
        longterm_memory_cap: int = 10,
        context_budget: int = 4096,
    ) -> None:
        self.epmn = epmn
        self.kubegraph = kubegraph
        self.env = env
        self.llm = llm or StubLLMClient()
        self.router = router or MetaCognitiveController()
        self.max_iters = max_iters
        self.longterm_memory_cap = longterm_memory_cap

        self.observer = MemoryAugmentedObserver(self.llm)
        self.probe = Probe(env)
        self.executor = Executor(env)
        self.compressor = Compressor(context_budget)

    def run(self, task: dict[str, Any]) -> DiagnosisTrajectory:
        """Execute one AOI incident loop and return its full trajectory."""

        problem_id = str(task.get("problem_id") or task.get("task_id") or "unknown")
        trajectory = DiagnosisTrajectory(problem_id=problem_id)

        symptoms = _initial_symptoms(task)
        query_vec = self._encode_symptoms(symptoms)
        memories, c_max = self._retrieve_epmn_memory(query_vec)

        history: list[str] = []
        previous_summary = ""
        compressed_context: str | None = None

        for iteration in range(1, self.max_iters + 1):
            if previous_summary:
                history.append(previous_summary)
                history = history[-self.longterm_memory_cap:]
                previous_summary = ""

            pathway = self.router.route(c_max)
            chains = self._kubegraph_chains(
                pathway=pathway,
                confidence=c_max,
                memories=memories,
                symptoms=symptoms,
            )

            decision = self.observer.decide(
                H=history,
                C_prev=compressed_context,
                task=task,
                memories=memories,
                chains=chains,
                pathway=pathway,
                iteration=iteration,
                max_iters=self.max_iters,
            )

            if decision.action == "Submit":
                trajectory.submission = {
                    "root_cause": decision.root_cause or decision.instruction,
                    "components": decision.components,
                    "confidence": decision.confidence,
                    "instruction": decision.instruction,
                }
                self._submit(task, trajectory.submission)
                trajectory.outcome = self._verify(task)
                return trajectory

            started = time.time()
            if decision.action == "Probe":
                raw = self.probe.run(
                    decision.instruction,
                    decision.target_namespace,
                    iteration=iteration,
                )
            else:
                raw = self.executor.run(
                    decision.instruction,
                    decision.target_namespace,
                    iteration=iteration,
                    executor_context={
                        "compressed_context": compressed_context,
                        "history": history,
                        "memory": _safe_count(memories),
                        "chains": _safe_count(chains),
                    },
                )

            compressed = self.compressor.compress(raw, llm=self.llm)
            compressed_context = compressed.compressed
            previous_summary = compressed.summary or decision.summary

            trajectory.steps.append(
                TrajectoryStep(
                    iter=iteration,
                    type=decision.action.lower(),
                    instruction=decision.instruction,
                    raw=raw,
                    compressed=compressed.compressed,
                    summary=compressed.summary,
                    pathway=pathway,
                    confidence=decision.confidence,
                )
            )

            symptoms = _evolve_symptoms(symptoms, compressed.summary)
            query_vec = self._encode_symptoms(symptoms)
            memories, c_max = self._retrieve_epmn_memory(query_vec)
            self.router.record_outcome(
                pathway,
                c_max,
                error=max(0.0, 1.0 - decision.confidence),
                latency_s=time.time() - started,
            )

        trajectory.timed_out = True
        trajectory.submission = {
            "root_cause": "timeout",
            "components": [],
            "confidence": 0.0,
            "instruction": "submit(timeout)",
        }
        self._submit(task, trajectory.submission)
        trajectory.outcome = self._verify(task)
        return trajectory

    def _encode_symptoms(self, symptoms: list[str]) -> np.ndarray:
        if self.epmn is not None:
            return self.epmn.embedder.encode_query(symptoms)
        return _hash_embedding(" ".join(symptoms))

    def _retrieve_epmn_memory(self, query_vec: np.ndarray) -> tuple[list[Any], float]:
        if self.epmn is None:
            return [], 0.0
        return self.epmn.retrieve(query_vec)

    def _kubegraph_chains(
        self,
        *,
        pathway: str,
        confidence: float,
        memories: list[Any],
        symptoms: list[str],
    ) -> list[Any]:
        if pathway != "analytical":
            return []
        hops = 2 if confidence > 0.5 else 4
        return list(
            self.kubegraph.chains(
                memories=memories,
                symptoms=symptoms,
                max_hops=hops,
            )
        )

    def _verify(self, task: dict[str, Any]) -> dict[str, Any] | None:
        namespace = task.get("namespace")
        if not namespace:
            return None
        return self.env.health(namespace)

    def _submit(self, task: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any] | None:
        if not hasattr(self.env, "submit"):
            return None

        payload = {
            "problem_id": str(task.get("problem_id") or task.get("task_id") or "unknown"),
            "task_id": str(task.get("task_id") or task.get("problem_id") or "unknown"),
            **submission,
        }
        return self.env.submit(payload)


def run(
    task: dict[str, Any],
    epmn: "EPMN | None",
    kubegraph: KubeGraph,
    llm: LLMClient,
    env: EnvClient,
    max_iters: int = 15,
) -> DiagnosisTrajectory:
    """Convenience entry point for the per-incident AOI loop."""

    return AOIRuntimeLoop(
        epmn=epmn,
        kubegraph=kubegraph,
        env=env,
        llm=llm,
        router=MetaCognitiveController(),
        max_iters=max_iters,
    ).run(task)


def _initial_symptoms(task: dict[str, Any]) -> list[str]:
    raw = task.get("symptoms")
    if isinstance(raw, str):
        symptoms = [raw]
    else:
        symptoms = [str(item) for item in raw or [] if item]

    for key in ("task_description", "description", "incident", "ticket"):
        value = task.get(key)
        if value:
            symptoms.append(str(value))

    if not symptoms:
        symptoms.append(str(task.get("problem_id") or task.get("task_id") or "unknown"))

    return list(dict.fromkeys(symptoms))[-8:]


def _evolve_symptoms(symptoms: list[str], new_signal: str) -> list[str]:
    if not new_signal:
        return symptoms
    return (symptoms + [new_signal])[-8:]


def _hash_embedding(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in re.findall(r"[a-zA-Z0-9_.-]+", text.lower()):
        vec[hash(token) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def _safe_count(items: Any) -> int:
    try:
        return len(items)
    except TypeError:
        return 0
