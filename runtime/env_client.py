"""Environment adapter interface.

Real deployments provide an implementation backed by P1a's HTTP/SSH adapter.
The fake client keeps the runtime executable without a Kubernetes cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class EnvClient(Protocol):
    def exec(self, cmd: str, mode: str) -> dict:
        """Execute a read or write command through the environment adapter."""

    def reset(self, task_id: str) -> dict:
        """Reset cluster and inject a task fault."""

    def health(self, namespace: str) -> dict:
        """Return ground-truth health from the environment."""

    def load_task(self, task_id: str) -> dict:
        """Load task metadata."""


@dataclass
class FakeEnvClient:
    responses: dict[str, dict] = field(default_factory=dict)
    recovered: bool = False

    def exec(self, cmd: str, mode: str) -> dict:
        if mode == "read" and not _is_read_command(cmd):
            return {"stdout": "", "stderr": "read mode rejected mutating command", "exit_code": 1, "rejected": True}
        return self.responses.get(
            cmd,
            {
                "stdout": f"fake {mode} result for: {cmd}",
                "stderr": "",
                "exit_code": 0,
                "rejected": False,
            },
        )

    def reset(self, task_id: str) -> dict:
        return {"ready": True, "task_id": task_id}

    def health(self, namespace: str) -> dict:
        return {"recovered": self.recovered, "healthy_pods": 0, "total_pods": 0, "slo_met": self.recovered, "detail": "fake"}

    def load_task(self, task_id: str) -> dict:
        return {"task_id": task_id, "problem_id": task_id, "namespace": "default", "symptoms": []}


def _is_read_command(cmd: str) -> bool:
    tokens = cmd.strip().split()
    return len(tokens) >= 3 and tokens[0] == "kubectl" and tokens[1] in {"get", "describe", "logs", "top"}

