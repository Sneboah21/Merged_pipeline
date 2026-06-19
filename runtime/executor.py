"""Write-gated Executor agent for AOI-style remediation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
import shlex
import time
from typing import Any

from .env_client import EnvClient


DEFAULT_WHITELIST = [
    r"^kubectl\s+rollout\s+restart\s+deployment[/.a-zA-Z0-9_-]*(\s+-n\s+[a-zA-Z0-9_-]+)?$",
    r"^kubectl\s+scale\s+deployment[/.a-zA-Z0-9_-]+.*--replicas=\d+.*$",
    r"^kubectl\s+apply\s+-f\s+[-./a-zA-Z0-9_]+$",
    r"^kubectl\s+patch\s+(deployment|configmap|service|pod|statefulset|daemonset)\s+[a-zA-Z0-9_.-]+.*$",
    r"^kubectl\s+set\s+(image|env|resources)\s+.*$",
    r"^kubectl\s+delete\s+pod\s+[a-zA-Z0-9_.-]+(\s+-n\s+[a-zA-Z0-9_-]+)?$",
    r"^kubectl\s+annotate\s+(deployment|pod|service)\s+[a-zA-Z0-9_.-]+.*$",
    r"^kubectl\s+label\s+(deployment|pod|service)\s+[a-zA-Z0-9_.-]+.*$",
]
UNSAFE_PATTERNS = (
    r"\brm\s+-rf\b",
    r"\bkubectl\s+delete\s+(namespace|ns|deployment|service|configmap)\b",
    r"\bkubectl\s+replace\s+--force\b",
    r"\bchmod\s+777\b",
    r"\bsudo\b",
)
ERROR_PATTERNS = (
    r"^error:",
    r"error from server",
    r"\(notfound\)",
    r"\(forbidden\)",
    r"\(badrequest\)",
    r"\(conflict\)",
    r"\(unauthorized\)",
    r"permission denied",
    r"command not found",
    r"failed to",
    r"unable to",
    r"not found",
    r"connection refused",
    r"timeout",
)


@dataclass(slots=True)
class Executor:
    """Executor with allowlist filtering, prechecks and bounded retry.

    AOI's full Executor lets an LLM generate repairs and then uses two-stage
    error recovery. In this codebase the Observer supplies the command, so this
    class implements the safety/execution half and a deterministic retry hook.
    """

    env: EnvClient
    whitelist: list[str] | None = None
    max_retries_per_round: int = 1
    successful_commands: list[dict[str, Any]] = field(default_factory=list)
    failed_commands: list[dict[str, Any]] = field(default_factory=list)
    failure_summaries: list[dict[str, Any]] = field(default_factory=list)

    def run(
        self,
        instruction: str,
        namespace: str | None = None,
        *,
        iteration: int = 1,
        executor_context: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        started = time.time()
        command = _extract_command(instruction)
        round_number = len(self.successful_commands) + len(self.failed_commands) + 1

        if not command:
            return self._reject("", "No executor command found", round_number, started)
        if not self._allowed(command):
            return self._reject(command, "Executor rejected unsafe or non-whitelisted command", round_number, started)

        precheck_command = _look_before_leap(command, namespace, executor_context)
        precheck = self.env.exec(precheck_command, mode="read")
        precheck = {**precheck, "command": precheck_command, "mode": "read-precheck"}

        result = self._exec_write(command, round_number)
        retry_used = False
        retry_records: list[dict[str, Any]] = []

        retry_count = 0
        while not _classify_result(result) and retry_count < self.max_retries_per_round:
            retry_count += 1
            retry_command, analysis = _correct_command(command, result)
            self.failure_summaries.append(
                {
                    "iteration": iteration,
                    "round": round_number,
                    "failed_command": command,
                    "error": result.get("stderr") or result.get("stdout", ""),
                    "analysis": analysis,
                }
            )
            if retry_command == command or not self._allowed(retry_command):
                break
            retry_used = True
            retry_result = self._exec_write(retry_command, round_number)
            retry_result["retry"] = retry_count
            retry_records.append(retry_result)
            command = retry_command
            result = retry_result

        success = _classify_result(result)
        result["success"] = success
        result["retry_used"] = retry_used
        result["precheck"] = precheck
        result["retries"] = retry_records
        result["executor_context"] = _compact_context(executor_context)
        result["duration_s"] = time.time() - started

        record = {
            "command": command,
            "result": result.get("stdout") or result.get("stderr", ""),
            "iteration": iteration,
            "round": round_number,
            "retry_used": retry_used,
        }
        if success:
            self.successful_commands.append(record)
        else:
            self.failed_commands.append(record)

        return {
            "mode": "write",
            "agent": "executor",
            "completed": True,
            "total_rounds": 1,
            "results": [result],
            "execution_history": _successful_history([result]),
            "successful_commands": len(self.successful_commands),
            "failed_commands": len(self.failed_commands),
            "successful_commands_list": list(self.successful_commands),
            "failed_commands_list": list(self.failed_commands),
            "failure_summaries": list(self.failure_summaries),
            "final_status": "COMPLETE" if success else "FAILED",
            "retries_used": 1 if retry_used else 0,
            "command": command,
            "stdout": result.get("stdout", ""),
            "stderr": result.get("stderr", ""),
            "exit_code": result.get("exit_code", 0),
            "rejected": bool(result.get("rejected", False)),
            "success": success,
            "precheck": precheck,
            "duration_s": time.time() - started,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

    def reset(self, *, keep_history: bool = True) -> None:
        if not keep_history:
            self.successful_commands.clear()
            self.failed_commands.clear()
            self.failure_summaries.clear()

    def _allowed(self, command: str) -> bool:
        command = command.strip()
        if not _is_kubectl(command):
            return False
        if any(re.search(pattern, command, re.IGNORECASE) for pattern in UNSAFE_PATTERNS):
            return False
        patterns = self.whitelist or DEFAULT_WHITELIST
        return any(re.match(pattern, command) for pattern in patterns)

    def _exec_write(self, command: str, round_number: int) -> dict[str, Any]:
        raw = self.env.exec(command, mode="write")
        return {
            **raw,
            "command": command,
            "round": round_number,
            "stdout": _deduplicate_text(str(raw.get("stdout", ""))),
            "stderr": _deduplicate_text(str(raw.get("stderr", ""))),
            "rejected": bool(raw.get("rejected", False)),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

    def _reject(self, command: str, reason: str, round_number: int, started: float) -> dict[str, Any]:
        result = {
            "mode": "write",
            "agent": "executor",
            "completed": True,
            "total_rounds": 1,
            "results": [],
            "execution_history": "",
            "successful_commands": len(self.successful_commands),
            "failed_commands": len(self.failed_commands) + 1,
            "successful_commands_list": list(self.successful_commands),
            "failed_commands_list": list(self.failed_commands),
            "failure_summaries": list(self.failure_summaries),
            "final_status": "REJECTED",
            "retries_used": 0,
            "command": command,
            "stdout": "",
            "stderr": reason,
            "exit_code": 1,
            "rejected": True,
            "success": False,
            "duration_s": time.time() - started,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        self.failed_commands.append({"command": command, "result": reason, "round": round_number})
        return result


def _extract_command(instruction: str) -> str:
    text = instruction or ""
    quoted = re.findall(r"`([^`]+)`", text)
    candidates = quoted or text.splitlines()
    for candidate in candidates:
        command = candidate.strip().strip("`")
        if command.startswith("kubectl "):
            return command
    return text.strip() if text.strip().startswith("kubectl ") else ""


def _is_kubectl(command: str) -> bool:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    return bool(tokens) and tokens[0] == "kubectl"


def _look_before_leap(command: str, namespace: str | None, context: dict[str, Any] | str | None) -> str:
    ns = _namespace_arg(namespace, context)
    lowered = command.lower()
    if " deployment" in lowered or " deployments" in lowered:
        return f"kubectl get deployments{ns}"
    if " configmap" in lowered or " configmaps" in lowered:
        return f"kubectl get configmaps{ns}"
    if " service" in lowered or " services" in lowered:
        return f"kubectl get services{ns}"
    if " statefulset" in lowered:
        return f"kubectl get statefulsets{ns}"
    if " daemonset" in lowered:
        return f"kubectl get daemonsets{ns}"
    return f"kubectl get pods{ns}"


def _namespace_arg(namespace: str | None, context: dict[str, Any] | str | None) -> str:
    ns = namespace
    if not ns and isinstance(context, dict):
        resources = context.get("resources", {})
        if isinstance(resources, dict):
            ns = resources.get("namespace")
    return f" -n {ns}" if ns else " -A"


def _classify_result(result: dict[str, Any]) -> bool:
    if result.get("rejected"):
        return False
    if int(result.get("exit_code", 0) or 0) != 0:
        return False
    text = f"{result.get('stderr', '')}\n{result.get('stdout', '')}"
    return not any(re.search(pattern, text, re.IGNORECASE) for pattern in ERROR_PATTERNS)


def _correct_command(command: str, result: dict[str, Any]) -> tuple[str, str]:
    stderr = str(result.get("stderr") or result.get("stdout") or "")
    if "not found" in stderr.lower() and " deployment/" in command:
        return command.replace(" deployment/", " deployment "), "Converted deployment/name to deployment name form."
    if "not found" in stderr.lower() and " pod/" in command:
        return command.replace(" pod/", " pod "), "Converted pod/name to pod name form."
    return command, "No deterministic safe correction available."


def _successful_history(results: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"Round {item['round']} [EXECUTE]: {item.get('command', '')}\nResult: {item.get('stdout', '')}"
        for item in results
        if item.get("success")
    )


def _compact_context(context: dict[str, Any] | str | None) -> Any:
    if isinstance(context, str):
        return context[:2000]
    return context


def _deduplicate_text(text: str) -> str:
    seen: set[str] = set()
    lines: list[str] = []
    for line in text.splitlines():
        normalized = re.sub(r"\s+", " ", line.strip())
        if normalized in seen:
            continue
        seen.add(normalized)
        lines.append(line.rstrip())
    return "\n".join(lines)

