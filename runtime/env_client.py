# """Environment adapter interface.

# Real deployments provide an implementation backed by P1a's HTTP/SSH adapter.
# The fake client keeps the runtime executable without a Kubernetes cluster.
# """

# from __future__ import annotations

# from dataclasses import dataclass, field
# from typing import Protocol


# class EnvClient(Protocol):
#     def exec(self, cmd: str, mode: str) -> dict:
#         """Execute a read or write command through the environment adapter."""

#     def reset(self, task_id: str) -> dict:
#         """Reset cluster and inject a task fault."""

#     def health(self, namespace: str) -> dict:
#         """Return ground-truth health from the environment."""

#     def load_task(self, task_id: str) -> dict:
#         """Load task metadata."""


# @dataclass
# class FakeEnvClient:
#     responses: dict[str, dict] = field(default_factory=dict)
#     recovered: bool = False

#     def exec(self, cmd: str, mode: str) -> dict:
#         if mode == "read" and not _is_read_command(cmd):
#             return {"stdout": "", "stderr": "read mode rejected mutating command", "exit_code": 1, "rejected": True}
#         return self.responses.get(
#             cmd,
#             {
#                 "stdout": f"fake {mode} result for: {cmd}",
#                 "stderr": "",
#                 "exit_code": 0,
#                 "rejected": False,
#             },
#         )

#     def reset(self, task_id: str) -> dict:
#         return {"ready": True, "task_id": task_id}

#     def health(self, namespace: str) -> dict:
#         return {"recovered": self.recovered, "healthy_pods": 0, "total_pods": 0, "slo_met": self.recovered, "detail": "fake"}

#     def load_task(self, task_id: str) -> dict:
#         return {"task_id": task_id, "problem_id": task_id, "namespace": "default", "symptoms": []}


# def _is_read_command(cmd: str) -> bool:
#     tokens = cmd.strip().split()
#     return len(tokens) >= 3 and tokens[0] == "kubectl" and tokens[1] in {"get", "describe", "logs", "top"}




"""Environment adapter interface.

Supports:
- FakeEnvClient for local/offline tests
- HttpEnvClient for real AIOpsLab env-server usage over Cloudflare/Tailscale
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests
from dotenv import load_dotenv

load_dotenv()


class EnvClient(Protocol):
    def exec(self, cmd: str, mode: str) -> dict:
        """Execute a read or write command through the environment adapter."""

    def reset(self, task_id: str) -> dict:
        """Reset cluster and inject a task fault."""

    def health(self, namespace: str | None = None) -> dict:
        """Return ground-truth health from the environment."""

    def load_task(self, task_id: str) -> dict:
        """Load task metadata."""

    def submit(self, submission: dict[str, Any]) -> dict:
        """Submit the final diagnosis/remediation result to the environment."""


@dataclass
class FakeEnvClient:
    responses: dict[str, dict] = field(default_factory=dict)
    recovered: bool = False

    def exec(self, cmd: str, mode: str) -> dict:
        if mode == "read" and not _is_read_command(cmd):
            return {
                "stdout": "",
                "stderr": "read mode rejected mutating command",
                "exit_code": 1,
                "rejected": True,
            }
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

    def health(self, namespace: str | None = None) -> dict:
        return {
            "recovered": self.recovered,
            "healthy_pods": 0,
            "total_pods": 0,
            "slo_met": self.recovered,
            "detail": "fake",
            "namespace": namespace,
        }

    def load_task(self, task_id: str) -> dict:
        return {
            "task_id": task_id,
            "problem_id": task_id,
            "namespace": "default",
            "symptoms": [],
        }

    def submit(self, submission: dict[str, Any]) -> dict:
        return {"submitted": True, "raw": submission}


@dataclass
class HttpEnvClient:
    server_url: str | None = None
    timeout: int = 60

    def __post_init__(self) -> None:
        env_url = os.environ.get("AIOPS_SERVER_URL")
        self.server_url = (self.server_url or env_url or "http://127.0.0.1:8002").rstrip("/")

    def _get(self, path: str, **params: Any) -> dict:
        url = f"{self.server_url}{path}"
        response = requests.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict:
        url = f"{self.server_url}{path}"
        response = requests.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def exec(self, cmd: str, mode: str) -> dict:
        if mode not in {"read", "write"}:
            raise ValueError("mode must be 'read' or 'write'")

        if mode == "read" and not _is_read_command(cmd):
            return {
                "stdout": "",
                "stderr": "read mode rejected mutating command",
                "exit_code": 1,
                "rejected": True,
            }

        payload = {
            "action": cmd,
            "mode": mode,
            "command": cmd,
        }

        try:
            result = self._post("/execute_action", payload)
        except requests.HTTPError as exc:
            return {
                "stdout": "",
                "stderr": f"HTTP error during execute_action: {exc}",
                "exit_code": 1,
                "rejected": False,
            }
        except requests.RequestException as exc:
            return {
                "stdout": "",
                "stderr": f"Connection error during execute_action: {exc}",
                "exit_code": 1,
                "rejected": False,
            }

        return {
            "stdout": result.get("stdout", ""),
            "stderr": result.get("stderr", ""),
            "exit_code": result.get("exit_code", 0),
            "rejected": result.get("rejected", False),
            "raw": result,
        }

    def reset(self, task_id: str) -> dict:
        payload = {
            "problem_id": task_id,
            "reset_if_exists": True,
        }
        try:
            result = self._post("/init_problem", payload)
        except requests.HTTPError as exc:
            return {"ready": False, "task_id": task_id, "error": f"HTTP error during init_problem: {exc}"}
        except requests.RequestException as exc:
            return {"ready": False, "task_id": task_id, "error": f"Connection error during init_problem: {exc}"}

        return {
            "ready": True,
            "task_id": task_id,
            "raw": result,
        }

    def health(self, namespace: str | None = None) -> dict:
        try:
            result = self._get("/health")
        except requests.HTTPError as exc:
            return {"healthy": False, "error": f"HTTP error during health check: {exc}", "namespace": namespace}
        except requests.RequestException as exc:
            return {"healthy": False, "error": f"Connection error during health check: {exc}", "namespace": namespace}

        result["namespace"] = namespace
        return result

    def load_task(self, task_id: str) -> dict:
        return {
            "task_id": task_id,
            "problem_id": task_id,
            "namespace": "default",
            "symptoms": [],
        }

    def submit(self, submission: dict[str, Any]) -> dict:
        try:
            result = self._post("/submit", submission)
        except requests.HTTPError as exc:
            return {"submitted": False, "error": f"HTTP error during submit: {exc}"}
        except requests.RequestException as exc:
            return {"submitted": False, "error": f"Connection error during submit: {exc}"}

        return {"submitted": True, "raw": result}


def _is_read_command(cmd: str) -> bool:
    tokens = cmd.strip().split()
    return len(tokens) >= 3 and tokens[0] == "kubectl" and tokens[1] in {"get", "describe", "logs", "top"}
