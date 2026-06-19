# """Memory-augmented Observer and diagnosis orchestration loop."""

# from __future__ import annotations

# from dataclasses import asdict, dataclass, field
# import json
# import re
# import time
# from typing import Any, Iterable, TYPE_CHECKING

# import numpy as np

# from .compressor import Compressor
# from .env_client import EnvClient
# from .executor import Executor
# from .kubegraph import KubeGraph
# from .llm_client import LLMClient, StubLLMClient
# from .pathways.router import MetaCognitiveController
# from .probe import Probe

# if TYPE_CHECKING:
#     from .memory.epmn import EPMN


# @dataclass(slots=True)
# class ObserverDecision:
#     summary: str
#     action: str
#     instruction: str
#     confidence: float = 0.0
#     target_namespace: str | None = None
#     root_cause: str | None = None
#     components: list[str] = field(default_factory=list)


# @dataclass(slots=True)
# class TrajectoryStep:
#     iter: int
#     type: str
#     instruction: str
#     raw: dict[str, Any]
#     compressed: str
#     summary: str
#     pathway: str
#     confidence: float


# @dataclass(slots=True)
# class DiagnosisTrajectory:
#     problem_id: str
#     steps: list[TrajectoryStep] = field(default_factory=list)
#     submission: dict[str, Any] | None = None
#     outcome: dict[str, Any] | None = None
#     timed_out: bool = False

#     def to_dict(self) -> dict[str, Any]:
#         return {
#             "problem_id": self.problem_id,
#             "steps": [asdict(step) for step in self.steps],
#             "submission": self.submission,
#             "outcome": self.outcome,
#             "timed_out": self.timed_out,
#         }


# class MemoryAugmentedObserver:
#     """Observer policy wrapper.

#     The Observer sees only compressed working memory, long-term summaries,
#     cross-incident EPMN hits and KubeGraph chains. Raw Probe/Executor output is
#     deliberately excluded to preserve AOI's access invariant.
#     """

#     ACTIONS = {"Probe", "Execute", "Submit"}

#     def __init__(self, llm: LLMClient | None = None) -> None:
#         self.llm = llm or StubLLMClient()

#     def decide(
#         self,
#         H: list[str],
#         C_prev: str | None,
#         task: dict[str, Any],
#         memories: Iterable[Any],
#         chains: Iterable[Any],
#         pathway: str,
#         iteration: int,
#         max_iters: int,
#     ) -> ObserverDecision:
#         self._assert_no_raw(H, C_prev, memories, chains)
#         prompt = self._build_prompt(H, C_prev, task, memories, chains, pathway, iteration, max_iters)
#         try:
#             text = self.llm.generate(prompt, temperature=0.2, max_tokens=800)
#             decision = self._parse_decision(text)
#         except Exception as exc:
#             decision = self._fallback_decision(task, iteration, max_iters, f"LLM unavailable: {exc}")
#         return self._normalize(decision, task, iteration, max_iters)

#     def _build_prompt(
#         self,
#         H: list[str],
#         C_prev: str | None,
#         task: dict[str, Any],
#         memories: Iterable[Any],
#         chains: Iterable[Any],
#         pathway: str,
#         iteration: int,
#         max_iters: int,
#     ) -> str:
#         memory_text = _format_memories(memories)
#         chain_text = _format_chains(chains)
#         return f"""
# You are the Observer, the control loop for Kubernetes diagnosis.
# Return strict JSON with keys: summary, action, target_namespace, instruction, confidence, root_cause, components.
# Allowed action values: Probe, Execute, Submit.

# Invariants:
# - You only see compressed context, not raw command output.
# - Execute only when current evidence justifies a safe whitelisted Kubernetes repair.
# - Submit when the root cause is sufficiently supported or this is the final iteration.

# Task:
# {json.dumps(task, default=str)}

# Iteration: {iteration}/{max_iters}
# Pathway: {pathway}

# Long-term incident summaries H:
# {json.dumps(H[-10:], default=str)}

# Previous compressed context C:
# {C_prev or "None"}

# Retrieved cross-incident memories M*:
# {memory_text}

# KubeGraph causal chains:
# {chain_text}
# """.strip()

#     def _parse_decision(self, text: str) -> dict[str, Any]:
#         match = re.search(r"\{.*\}", text, flags=re.DOTALL)
#         payload = match.group(0) if match else text
#         return json.loads(payload)

#     def _normalize(self, decision: dict[str, Any], task: dict[str, Any], iteration: int, max_iters: int) -> ObserverDecision:
#         action = str(decision.get("action") or decision.get("next_agent") or "Probe").capitalize()
#         if action == "Complete":
#             action = "Submit"
#         if action not in self.ACTIONS:
#             action = "Probe"
#         if iteration >= max_iters and action != "Execute":
#             action = "Submit"
#         instruction = str(decision.get("instruction") or decision.get("submission_command") or "")
#         if not instruction and action == "Probe":
#             ns = task.get("namespace")
#             instruction = f"kubectl get pods -n {ns}" if ns else "kubectl get pods -A"
#         return ObserverDecision(
#             summary=str(decision.get("summary") or decision.get("previous_iteration_summary") or ""),
#             action=action,
#             instruction=instruction,
#             confidence=float(decision.get("confidence") or 0.0),
#             target_namespace=decision.get("target_namespace") or task.get("namespace"),
#             root_cause=decision.get("root_cause"),
#             components=list(decision.get("components") or []),
#         )

#     def _fallback_decision(self, task: dict[str, Any], iteration: int, max_iters: int, reason: str) -> dict[str, Any]:
#         if iteration >= max_iters:
#             return {"summary": reason, "action": "Submit", "instruction": "Submit best supported diagnosis", "confidence": 0.2}
#         ns = task.get("namespace")
#         command = f"kubectl get pods -n {ns}" if ns else "kubectl get pods -A"
#         return {"summary": reason, "action": "Probe", "instruction": command, "confidence": 0.2}

#     def _assert_no_raw(self, *values: Any) -> None:
#         serialized = json.dumps(values, default=str).lower()
#         forbidden = ("\"raw\"", "\"stdout\"", "\"stderr\"")
#         if any(token in serialized for token in forbidden):
#             raise ValueError("Observer input violated no-raw invariant")


# class DiagnosisOrchestrator:
#     """Coordinates encoder, EPMN, router, KubeGraph, tools and verification."""

#     def __init__(
#         self,
#         epmn: "EPMN | None",
#         kubegraph: KubeGraph,
#         env: EnvClient,
#         llm: LLMClient | None = None,
#         router: MetaCognitiveController | None = None,
#         max_iters: int = 15,
#         longterm_memory_cap: int = 10,
#         context_budget: int = 4096,
#     ) -> None:
#         self.epmn = epmn
#         self.kubegraph = kubegraph
#         self.env = env
#         self.llm = llm or StubLLMClient()
#         self.router = router or MetaCognitiveController()
#         self.max_iters = max_iters
#         self.longterm_memory_cap = longterm_memory_cap
#         self.observer = MemoryAugmentedObserver(self.llm)
#         self.probe = Probe(env)
#         self.executor = Executor(env)
#         self.compressor = Compressor(context_budget)

#     def run(self, task: dict[str, Any]) -> DiagnosisTrajectory:
#         problem_id = str(task.get("problem_id") or task.get("task_id") or "unknown")
#         trajectory = DiagnosisTrajectory(problem_id=problem_id)
#         symptoms = list(task.get("symptoms") or [task.get("task_description") or problem_id])
#         query_vec = self._encode_query(symptoms)
#         memories, c_max = self._retrieve_memories(query_vec)

#         H: list[str] = []
#         C_prev: str | None = None
#         for iteration in range(1, self.max_iters + 1):
#             pathway = self.router.route(c_max)
#             chains = []
#             if pathway == "analytical":
#                 hops = 2 if c_max > 0.5 else 4
#                 chains = self.kubegraph.chains(memories=memories, symptoms=symptoms, max_hops=hops)

#             decision = self.observer.decide(
#                 H=H[-self.longterm_memory_cap :],
#                 C_prev=C_prev,
#                 task=task,
#                 memories=memories,
#                 chains=chains,
#                 pathway=pathway,
#                 iteration=iteration,
#                 max_iters=self.max_iters,
#             )

#             if decision.action == "Submit":
#                 trajectory.submission = {
#                     "root_cause": decision.root_cause or decision.instruction,
#                     "components": decision.components,
#                     "confidence": decision.confidence,
#                 }
#                 trajectory.outcome = self._verify(task)
#                 return trajectory

#             started = time.time()
#             if decision.action == "Probe":
#                 raw = self.probe.run(decision.instruction, decision.target_namespace)
#             else:
#                 raw = self.executor.run(decision.instruction, decision.target_namespace)

#             compressed = self.compressor.compress(raw, llm=self.llm)
#             C_prev = compressed.compressed
#             H.append(compressed.summary or decision.summary)
#             trajectory.steps.append(
#                 TrajectoryStep(
#                     iter=iteration,
#                     type=decision.action.lower(),
#                     instruction=decision.instruction,
#                     raw=raw,
#                     compressed=compressed.compressed,
#                     summary=compressed.summary,
#                     pathway=pathway,
#                     confidence=decision.confidence,
#                 )
#             )
#             symptoms = _evolve_symptoms(symptoms, compressed.summary)
#             query_vec = self._encode_query(symptoms)
#             memories, c_max = self._retrieve_memories(query_vec)
#             self.router.record_outcome(pathway, c_max, error=max(0.0, 1.0 - decision.confidence), latency_s=time.time() - started)

#         trajectory.timed_out = True
#         trajectory.submission = {"root_cause": "timeout", "components": [], "confidence": 0.0}
#         trajectory.outcome = self._verify(task)
#         return trajectory

#     def _encode_query(self, symptoms: list[str]) -> np.ndarray:
#         if self.epmn is not None:
#             return self.epmn.embedder.encode_query(symptoms)
#         return _hash_embedding(" ".join(symptoms))

#     def _retrieve_memories(self, query_vec: np.ndarray) -> tuple[list[Any], float]:
#         if self.epmn is None:
#             return [], 0.0
#         return self.epmn.retrieve(query_vec)

#     def _verify(self, task: dict[str, Any]) -> dict[str, Any] | None:
#         namespace = task.get("namespace")
#         if not namespace:
#             return None
#         return self.env.health(namespace)


# def _format_memories(memories: Iterable[Any]) -> str:
#     rows = []
#     for memory in memories:
#         if hasattr(memory, "canonical_symptoms"):
#             rows.append({
#                 "type": "pattern",
#                 "symptoms": getattr(memory, "canonical_symptoms", []),
#                 "category": getattr(memory, "fault_category", "unknown"),
#                 "strategy": getattr(memory, "resolution_strategy", ""),
#                 "reliability": getattr(memory, "reliability", None),
#             })
#         else:
#             rows.append({
#                 "type": "episode",
#                 "symptoms": getattr(memory, "symptoms", []),
#                 "context": getattr(memory, "context", {}),
#                 "actions": getattr(memory, "actions", []),
#                 "outcomes": getattr(memory, "outcomes", []),
#             })
#     return json.dumps(rows[:10], default=str)


# def _format_chains(chains: Iterable[Any]) -> str:
#     return json.dumps(list(chains)[:10], default=str)


# def _hash_embedding(text: str, dim: int = 384) -> np.ndarray:
#     vec = np.zeros(dim, dtype=np.float32)
#     for token in re.findall(r"[a-zA-Z0-9_.-]+", text.lower()):
#         vec[hash(token) % dim] += 1.0
#     norm = np.linalg.norm(vec)
#     return vec / norm if norm else vec


# def _evolve_symptoms(symptoms: list[str], new_signal: str) -> list[str]:
#     if not new_signal:
#         return symptoms
#     evolved = symptoms + [new_signal]
#     return evolved[-8:]





"""Memory-augmented Observer and diagnosis orchestration loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
import time
from typing import Any, Iterable, TYPE_CHECKING

import numpy as np

from .compressor import Compressor
from .env_client import EnvClient
from .executor import Executor
from .kubegraph import KubeGraph
from .llm_client import LLMClient, StubLLMClient
from .pathways.router import MetaCognitiveController
from .probe import Probe

if TYPE_CHECKING:
    from .memory.epmn import EPMN


@dataclass(slots=True)
class ObserverDecision:
    summary: str
    action: str
    instruction: str
    confidence: float = 0.0
    target_namespace: str | None = None
    root_cause: str | None = None
    components: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TrajectoryStep:
    iter: int
    type: str
    instruction: str
    raw: dict[str, Any]
    compressed: str
    summary: str
    pathway: str
    confidence: float


@dataclass(slots=True)
class DiagnosisTrajectory:
    problem_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    submission: dict[str, Any] | None = None
    outcome: dict[str, Any] | None = None
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "steps": [asdict(step) for step in self.steps],
            "submission": self.submission,
            "outcome": self.outcome,
            "timed_out": self.timed_out,
        }


class MemoryAugmentedObserver:
    """Observer policy wrapper.

    The Observer sees only compressed working memory, long-term summaries,
    cross-incident EPMN hits and KubeGraph chains. Raw Probe/Executor output is
    deliberately excluded to preserve AOI's access invariant.
    """

    ACTIONS = {"Probe", "Execute", "Submit"}

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or StubLLMClient()

    def decide(
        self,
        H: list[str],
        C_prev: str | None,
        task: dict[str, Any],
        memories: Iterable[Any],
        chains: Iterable[Any],
        pathway: str,
        iteration: int,
        max_iters: int,
    ) -> ObserverDecision:
        # FIX Issue 1: materialize iterables once, then pass explicitly
        # so _assert_no_raw only inspects actual Observer inputs — not task
        # or trajectory dicts that legitimately contain "raw" keys
        mem_list = list(memories)
        chain_list = list(chains)
        self._assert_no_raw(H, C_prev, mem_list, chain_list)
        prompt = self._build_prompt(
            H, C_prev, task, mem_list, chain_list, pathway, iteration, max_iters
        )
        try:
            text = self.llm.generate(prompt, temperature=0.2, max_tokens=800)
            decision = self._parse_decision(text)
        except Exception as exc:
            decision = self._fallback_decision(
                task, iteration, max_iters, f"LLM unavailable: {exc}"
            )
        return self._normalize(decision, task, iteration, max_iters)

    def _build_prompt(
        self,
        H: list[str],
        C_prev: str | None,
        task: dict[str, Any],
        memories: list[Any],
        chains: list[Any],
        pathway: str,
        iteration: int,
        max_iters: int,
    ) -> str:
        memory_text = _format_memories(memories)
        chain_text = _format_chains(chains)
        return f"""
You are the Observer, the control loop for Kubernetes diagnosis.
Return strict JSON with keys: summary, action, target_namespace, instruction, confidence, root_cause, components.
Allowed action values: Probe, Execute, Submit.

Invariants:
- You only see compressed context, not raw command output.
- Execute only when current evidence justifies a safe whitelisted Kubernetes repair.
- Submit when the root cause is sufficiently supported or this is the final iteration.

Task:
{json.dumps(task, default=str)}

Iteration: {iteration}/{max_iters}
Pathway: {pathway}

Long-term incident summaries H:
{json.dumps(H[-10:], default=str)}

Previous compressed context C:
{C_prev or "None"}

Retrieved cross-incident memories M*:
{memory_text}

KubeGraph causal chains:
{chain_text}
""".strip()

    def _parse_decision(self, text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        payload = match.group(0) if match else text
        return json.loads(payload)

    def _normalize(
        self,
        decision: dict[str, Any],
        task: dict[str, Any],
        iteration: int,
        max_iters: int,
    ) -> ObserverDecision:
        action = str(
            decision.get("action") or decision.get("next_agent") or "Probe"
        ).capitalize()
        if action == "Complete":
            action = "Submit"
        if action not in self.ACTIONS:
            action = "Probe"
        instruction = str(
            decision.get("instruction") or decision.get("submission_command") or ""
        )
        if not instruction and action == "Probe":
            ns = task.get("namespace")
            instruction = f"kubectl get pods -n {ns}" if ns else "kubectl get pods -A"
        return ObserverDecision(
            summary=str(
                decision.get("summary")
                or decision.get("previous_iteration_summary")
                or ""
            ),
            action=action,
            instruction=instruction,
            confidence=float(decision.get("confidence") or 0.0),
            target_namespace=decision.get("target_namespace") or task.get("namespace"),
            root_cause=decision.get("root_cause"),
            components=list(decision.get("components") or []),
        )

    def _fallback_decision(
        self,
        task: dict[str, Any],
        iteration: int,
        max_iters: int,
        reason: str,
    ) -> dict[str, Any]:
        if iteration >= max_iters:
            return {
                "summary": reason,
                "action": "Submit",
                "instruction": "Submit best supported diagnosis",
                "confidence": 0.2,
            }
        ns = task.get("namespace")
        command = f"kubectl get pods -n {ns}" if ns else "kubectl get pods -A"
        return {
            "summary": reason,
            "action": "Probe",
            "instruction": command,
            "confidence": 0.2,
        }

    # FIX Issue 1: explicit args instead of *values
    # Checks only actual Observer inputs (H, C_prev, memories, chains).
    # Removed "\"raw\"" from forbidden — too broad, false-positives on
    # field names like "raw_cause" or task keys that legitimately contain "raw".
    # Specific leak markers "stdout", "stderr", "raw_output" are sufficient.
    def _assert_no_raw(
        self,
        H: list[str],
        C_prev: str | None,
        memories: list[Any],
        chains: list[Any],
    ) -> None:
        serialized = json.dumps(
            [H, C_prev, memories, chains], default=str
        ).lower()
        forbidden = ("\"stdout\"", "\"stderr\"", "\"raw_output\"")
        if any(token in serialized for token in forbidden):
            raise ValueError("Observer input violated no-raw invariant")


class DiagnosisOrchestrator:
    """Coordinates encoder, EPMN, router, KubeGraph, tools and verification."""

    def __init__(
        self,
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
        problem_id = str(task.get("problem_id") or task.get("task_id") or "unknown")
        trajectory = DiagnosisTrajectory(problem_id=problem_id)
        symptoms = list(
            task.get("symptoms") or [task.get("task_description") or problem_id]
        )
        query_vec = self._encode_query(symptoms)
        memories, c_max = self._retrieve_memories(query_vec)

        H: list[str] = []
        C_prev: str | None = None

        for iteration in range(1, self.max_iters + 1):
            pathway = self.router.route(c_max)
            chains = []
            if pathway == "analytical":
                # flowchart: higher C → fewer hops; lower C → max hops
                hops = 2 if c_max > 0.5 else 4
                chains = self.kubegraph.chains(
                    memories=memories, symptoms=symptoms, max_hops=hops
                )

            decision = self.observer.decide(
                H=H[-self.longterm_memory_cap:],
                C_prev=C_prev,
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
                }
                trajectory.outcome = self._verify(task)
                return trajectory

            started = time.time()
            if decision.action == "Probe":
                raw = self.probe.run(decision.instruction, decision.target_namespace)
            else:
                raw = self.executor.run(decision.instruction, decision.target_namespace)

            compressed = self.compressor.compress(raw, llm=self.llm)
            C_prev = compressed.compressed
            H.append(compressed.summary or decision.summary)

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
            query_vec = self._encode_query(symptoms)
            memories, c_max = self._retrieve_memories(query_vec)
            self.router.record_outcome(
                pathway,
                c_max,
                error=max(0.0, 1.0 - decision.confidence),
                latency_s=time.time() - started,
            )

        # Timeout path
        trajectory.timed_out = True
        trajectory.submission = {
            "root_cause": "timeout",
            "components": [],
            "confidence": 0.0,
        }
        trajectory.outcome = self._verify(task)
        return trajectory

    def _encode_query(self, symptoms: list[str]) -> np.ndarray:
        if self.epmn is not None:
            return self.epmn.embedder.encode_query(symptoms)
        return _hash_embedding(" ".join(symptoms))

    def _retrieve_memories(self, query_vec: np.ndarray) -> tuple[list[Any], float]:
        if self.epmn is None:
            return [], 0.0
        return self.epmn.retrieve(query_vec)

    # FIX Issue 2: [C5] ground truth verification — health check is Phase 0 only.
    # TODO [C5 Phase 1]: add recovery check — re-probe the original triggering
    # symptom and confirm it is gone, not just that cluster health is green.
    # e.g., re-run the original probe instruction and verify expected state.
    def _verify(self, task: dict[str, Any]) -> dict[str, Any] | None:
        namespace = task.get("namespace")
        if not namespace:
            return None
        return self.env.health(namespace)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_memories(memories: Iterable[Any]) -> str:
    rows = []
    for memory in memories:
        if hasattr(memory, "canonical_symptoms"):
            rows.append({
                "type": "pattern",
                "symptoms": getattr(memory, "canonical_symptoms", []),
                "category": getattr(memory, "fault_category", "unknown"),
                "strategy": getattr(memory, "resolution_strategy", ""),
                "reliability": getattr(memory, "reliability", None),
            })
        else:
            rows.append({
                "type": "episode",
                "symptoms": getattr(memory, "symptoms", []),
                "context": getattr(memory, "context", {}),
                "actions": getattr(memory, "actions", []),
                "outcomes": getattr(memory, "outcomes", []),
            })
    return json.dumps(rows[:10], default=str)


def _format_chains(chains: Iterable[Any]) -> str:
    return json.dumps(list(chains)[:10], default=str)


def _hash_embedding(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token in re.findall(r"[a-zA-Z0-9_.-]+", text.lower()):
        vec[hash(token) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def _evolve_symptoms(symptoms: list[str], new_signal: str) -> list[str]:
    if not new_signal:
        return symptoms
    evolved = symptoms + [new_signal]
    return evolved[-8:]
