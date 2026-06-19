"""Read-only Probe agent for AOI-style Kubernetes diagnosis.

The Probe is controlled by the Observer. It never mutates cluster state, never
calls the Compressor directly, and returns raw execution records for the
Observer loop to pass into the Compressor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
import shlex
import time
from typing import Any

from .env_client import EnvClient


READ_ONLY_VERBS = {"get", "describe", "logs", "top"}
TRANSIENT_ERROR_TERMS = (
    "timeout",
    "timed out",
    "temporarily",
    "connection refused",
    "too many requests",
    "i/o timeout",
)
ERROR_PATTERNS = (
    r"^error",
    r"error from server",
    r"syntax error",
    r"forbidden",
    r"unauthorized",
    r"command not found",
)


@dataclass(slots=True)
class Probe:
    """Bounded, read-only command runner.

    This is a minimal compatible version of AOI's ProbeAgent: it keeps
    successful/failed command history, supports bounded rounds and retries, and
    records baseline context for early iterations. LLM command generation from
    AOI is intentionally left to the Observer in this codebase.
    """

    env: EnvClient
    max_rounds: int = 5
    max_retries_per_round: int = 1
    successful_commands: list[dict[str, Any]] = field(default_factory=list)
    failed_commands: list[dict[str, Any]] = field(default_factory=list)
    baseline_context: str = ""

    def run(
        self,
        instruction: str,
        namespace: str | None = None,
        *,
        iteration: int = 1,
        probe_context: dict[str, Any] | str | None = None,
        max_rounds: int | None = None,
    ) -> dict[str, Any]:
        """Run read-only probe commands requested by the Observer.

        Returns raw results only. The caller must pass this result to the
        Compressor before the Observer sees it again.
        """

        started = time.time()
        commands = _extract_commands(instruction)
        if not commands:
            commands = [_default_probe_command(namespace)]

        limit = max_rounds or self.max_rounds
        results: list[dict[str, Any]] = []

        for round_number, command in enumerate(commands[:limit], start=1):
            if not _is_read_only_kubectl(command):
                result = _rejected_result(
                    command=command,
                    round_number=round_number,
                    reason="Probe rejected non-read-only command",
                )
                self.failed_commands.append(_history_record(command, result, iteration, round_number))
                results.append(result)
                continue

            result = self._exec_read(command, round_number)
            retry_used = False

            retry_count = 0
            while (
                not _classify_result(result)
                and _is_transient(result.get("stderr", "") or result.get("stdout", ""))
                and retry_count < self.max_retries_per_round
            ):
                retry_count += 1
                retry_used = True
                retry_result = self._exec_read(command, round_number)
                retry_result["retry"] = retry_count
                result = retry_result

            result["retry_used"] = retry_used
            result["success"] = _classify_result(result)
            result["focus_area"] = _focus_from_context(probe_context)
            results.append(result)

            if result["success"]:
                self.successful_commands.append(_history_record(command, result, iteration, round_number, include_result=False))
                if iteration <= 2:
                    self.baseline_context += _baseline_entry(iteration, round_number, command, result)
            else:
                self.failed_commands.append(_history_record(command, result, iteration, round_number))

        completed = len(results) < limit or len(commands) <= limit
        stdout = "\n".join(str(item.get("stdout", "")) for item in results if item.get("stdout"))
        stderr = "\n".join(str(item.get("stderr", "")) for item in results if item.get("stderr"))

        return {
            "mode": "read",
            "agent": "probe",
            "completed": completed,
            "total_rounds": len(results),
            "results": results,
            "probe_history": _successful_history(results),
            "successful_commands_list": list(self.successful_commands),
            "failed_commands_list": list(self.failed_commands),
            "successful_commands": len(self.successful_commands),
            "failed_commands": len(self.failed_commands),
            "final_status": "COMPLETE" if completed else "MAX_ROUNDS",
            "retries_used": sum(1 for item in results if item.get("retry_used")),
            "baseline_context": self.baseline_context,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": 0 if all(item.get("success") for item in results) else 1,
            "rejected": any(item.get("rejected") for item in results),
            "duration_s": time.time() - started,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

    def reset(self, *, keep_history: bool = True) -> None:
        if not keep_history:
            self.successful_commands.clear()
            self.failed_commands.clear()
            self.baseline_context = ""

    def _exec_read(self, command: str, round_number: int) -> dict[str, Any]:
        raw = self.env.exec(command, mode="read")
        stdout = _deduplicate_text(str(raw.get("stdout", "")))
        stderr = _deduplicate_text(str(raw.get("stderr", "")))
        return {
            **raw,
            "command": command,
            "round": round_number,
            "stdout": stdout,
            "stderr": stderr,
            "rejected": bool(raw.get("rejected", False)),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }


def _extract_commands(instruction: str) -> list[str]:
    text = instruction or ""
    matches = re.findall(r"`([^`]+)`", text)
    if matches:
        text = "\n".join(matches)

    commands: list[str] = []
    for chunk in re.split(r"\n|&&", text):
        command = chunk.strip().strip("`")
        if not command:
            continue
        if command.startswith("kubectl "):
            commands.append(command)
    return commands


def _is_read_only_kubectl(command: str) -> bool:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    return len(tokens) >= 3 and tokens[0] == "kubectl" and tokens[1] in READ_ONLY_VERBS


def _default_probe_command(namespace: str | None) -> str:
    if namespace:
        return f"kubectl get pods -n {namespace}"
    return "kubectl get pods -A"


def _classify_result(result: dict[str, Any]) -> bool:
    if result.get("rejected"):
        return False
    if int(result.get("exit_code", 0) or 0) != 0:
        return False
    text = f"{result.get('stderr', '')}\n{result.get('stdout', '')}"
    return not any(re.search(pattern, text, re.IGNORECASE) for pattern in ERROR_PATTERNS)


def _is_transient(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in TRANSIENT_ERROR_TERMS)


def _rejected_result(command: str, round_number: int, reason: str) -> dict[str, Any]:
    return {
        "command": command,
        "round": round_number,
        "stdout": "",
        "stderr": reason,
        "exit_code": 1,
        "rejected": True,
        "success": False,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


def _history_record(
    command: str,
    result: dict[str, Any],
    iteration: int,
    round_number: int,
    *,
    include_result: bool = True,
) -> dict[str, Any]:
    record = {"command": command, "iteration": iteration, "round": round_number}
    if include_result:
        record["result"] = result.get("stderr") or result.get("stdout", "")
    return record


def _baseline_entry(iteration: int, round_number: int, command: str, result: dict[str, Any]) -> str:
    body = result.get("stdout") or result.get("stderr", "")
    return f"\n### Iteration {iteration}, Round {round_number}\n**Command**: {command}\n**Result**:\n{body}\n"


def _successful_history(results: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"Round {item['round']}: {item['command']}\nResult: {item.get('stdout', '')}"
        for item in results
        if item.get("success")
    )


def _focus_from_context(context: dict[str, Any] | str | None) -> str:
    if isinstance(context, dict):
        focus = context.get("investigation_focus", {})
        if isinstance(focus, dict):
            return str(focus.get("investigation_type", ""))
    return ""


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

