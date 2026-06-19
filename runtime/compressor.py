"""AOI-style working-memory Compressor.

The Compressor is the only component that converts Probe/Executor raw output
into context the Observer may read. It performs cleanup/deduplication first,
then keeps, directly compresses, or sliding-window compresses each raw round
under a strict budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import re
from typing import Any, Iterable

from .llm_client import LLMClient


@dataclass(slots=True)
class RawContextRecord:
    source_agent: str
    raw_output: Any
    command: str = ""
    round_number: int = 1
    success: bool = True
    execution_time: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass(slots=True)
class CompressionResult:
    compressed: str
    summary: str
    original_size: int = 0
    compressed_size: int = 0
    compression_ratio: float = 0.0
    key_findings: list[str] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)


class Compressor:
    def __init__(
        self,
        budget: int = 4096,
        *,
        window_size: int = 8000,
        overlap_size: int = 0,
        min_compress_length: int = 500,
        max_context_tokens: int = 35000,
    ) -> None:
        self.budget = budget
        self.window_size = window_size
        self.overlap_size = overlap_size
        self.min_compress_length = min_compress_length
        self.max_context_tokens = max_context_tokens

    def compress(
        self,
        raw: dict[str, Any] | list[dict[str, Any]] | str,
        llm: LLMClient | None = None,
        budget: int | None = None,
    ) -> CompressionResult:
        """Compress raw Probe/Executor output into Observer-safe context."""

        limit = budget or self.budget
        records = self._to_records(raw)
        original_text = "\n\n".join(_record_output_text(record) for record in records)
        original_size = len(original_text)

        if not records:
            compressed = "[NO DATA TO COMPRESS]"
            return CompressionResult(compressed=compressed, summary=compressed, original_size=0, compressed_size=len(compressed))

        structured = self._structure_records(records, llm=llm, budget=limit)
        compressed = _clip_words(structured, limit)
        summary = _clip_words(_summarize(compressed), 160)
        key_findings = _extract_key_findings(compressed)
        compressed_size = len(compressed)
        ratio = 1.0 - (compressed_size / original_size) if original_size and compressed_size < original_size else 0.0

        return CompressionResult(
            compressed=compressed,
            summary=summary,
            original_size=original_size,
            compressed_size=compressed_size,
            compression_ratio=ratio,
            key_findings=key_findings,
            timeline=_timeline(records),
        )

    def _structure_records(self, records: list[RawContextRecord], llm: LLMClient | None, budget: int) -> str:
        threshold_per_round = max(128, budget // max(1, len(records)))
        output_parts: list[str] = []

        for index, record in enumerate(sorted(records, key=lambda item: item.round_number), start=1):
            output = _deduplicate_text(_record_output_text(record))
            output_tokens = _estimate_tokens(output)

            if output_tokens <= threshold_per_round or len(output) < self.min_compress_length:
                final_output = output
            elif output_tokens < self.max_context_tokens:
                final_output = self._compress_single(output, llm, target_tokens=threshold_per_round)
            else:
                final_output = self._sliding_window_compress(output, llm, target_tokens=max(64, threshold_per_round))

            if len(records) > 1:
                output_parts.append(f"[Round {record.round_number}]")
            output_parts.append(f"**Source**: {record.source_agent}")
            if record.command:
                output_parts.append(f"**Command**: `{record.command}`")
            output_parts.append(f"**Success**: {record.success}")
            output_parts.append("**Result**:")
            output_parts.append(final_output)
            if index < len(records):
                output_parts.append("")

        return "\n".join(output_parts)

    def _compress_single(self, text: str, llm: LLMClient | None, target_tokens: int) -> str:
        if llm is None:
            return _heuristic_compress(text, target_tokens)

        prompt = (
            "Compress this Kubernetes diagnostic output for an incident Observer. "
            "Preserve exact resource names, namespaces, commands, statuses, errors, warnings, "
            "restart counts, timestamps, and causal clues. Remove repeated/noisy lines. "
            f"Keep the answer under {target_tokens} words.\n\n{text[:20000]}"
        )
        try:
            return llm.generate(prompt, max_tokens=min(target_tokens, 2048))
        except Exception:
            return _heuristic_compress(text, target_tokens)

    def _sliding_window_compress(self, text: str, llm: LLMClient | None, target_tokens: int) -> str:
        windows = _split_text_into_windows(text, self.max_context_tokens, self.overlap_size)
        per_window = max(64, target_tokens // max(1, len(windows)))
        compressed_windows = [
            self._compress_single(window, llm, target_tokens=per_window)
            for window in windows
        ]
        return "\n\n".join(
            f"[Window {idx + 1}/{len(compressed_windows)}]\n{content}"
            for idx, content in enumerate(compressed_windows)
        )

    def _to_records(self, raw: dict[str, Any] | list[dict[str, Any]] | str) -> list[RawContextRecord]:
        if isinstance(raw, str):
            return [RawContextRecord(source_agent="unknown", raw_output=raw)]
        if isinstance(raw, list):
            return [self._dict_to_record(item, index + 1, source_agent="unknown") for index, item in enumerate(raw)]

        source_agent = str(raw.get("agent") or raw.get("mode") or "unknown")
        if isinstance(raw.get("results"), list) and raw["results"]:
            return [
                self._dict_to_record(item, index + 1, source_agent=source_agent)
                for index, item in enumerate(raw["results"])
            ]
        return [self._dict_to_record(raw, 1, source_agent=source_agent)]

    def _dict_to_record(self, item: dict[str, Any], fallback_round: int, source_agent: str) -> RawContextRecord:
        return RawContextRecord(
            source_agent=str(item.get("agent") or item.get("mode") or source_agent),
            raw_output=item,
            command=str(item.get("command", "")),
            round_number=int(item.get("round") or fallback_round),
            success=bool(item.get("success", not item.get("rejected", False) and int(item.get("exit_code", 0) or 0) == 0)),
            execution_time=float(item.get("duration_s", 0.0) or 0.0),
            metadata={k: v for k, v in item.items() if k not in {"stdout", "stderr"}},
            created_at=str(item.get("timestamp") or datetime.utcnow().isoformat() + "Z"),
        )


def _record_output_text(record: RawContextRecord) -> str:
    raw = record.raw_output
    if isinstance(raw, dict):
        parts = []
        for key in ("command", "stdout", "stderr", "exit_code", "rejected", "success", "precheck"):
            if key in raw:
                value = raw[key]
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, indent=2, default=str)
                parts.append(f"{key}: {value}")
        return "\n".join(parts)
    if isinstance(raw, list):
        return json.dumps(raw, indent=2, default=str)
    return str(raw)


def _deduplicate_text(text: str) -> str:
    seen: set[str] = set()
    lines: list[str] = []
    for line in text.splitlines():
        normalized = re.sub(r"\s+", " ", line.strip())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        lines.append(line.rstrip())
    return "\n".join(lines)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_text_into_windows(text: str, window_size_tokens: int, overlap_tokens: int) -> list[str]:
    chars_per_token = 4
    window_size_chars = max(1, window_size_tokens * chars_per_token)
    overlap_chars = max(0, overlap_tokens * chars_per_token)
    step_size = max(1, window_size_chars - overlap_chars)

    windows = []
    start = 0
    while start < len(text):
        end = min(start + window_size_chars, len(text))
        windows.append(text[start:end])
        if end >= len(text):
            break
        start += step_size
    return windows


def _heuristic_compress(text: str, target_words: int) -> str:
    lines = text.splitlines()
    signal_lines = [
        line for line in lines
        if any(term in line.lower() for term in ("error", "warning", "failed", "crash", "pending", "backoff", "restart", "unhealthy", "forbidden"))
    ]
    selected = signal_lines or lines
    clipped = _clip_words("\n".join(selected), target_words)
    if len(clipped.split()) < min(target_words, 80) and selected is not lines:
        clipped = _clip_words(clipped + "\n" + "\n".join(lines[:20]), target_words)
    return clipped


def _clip_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + " ... [truncated]"


def _summarize(text: str) -> str:
    findings = _extract_key_findings(text)
    if findings:
        return " | ".join(findings[:4])
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[:4]) if lines else "[NO SIGNALS]"


def _extract_key_findings(text: str) -> list[str]:
    findings = []
    for line in text.splitlines():
        lowered = line.lower()
        if any(term in lowered for term in ("error", "warning", "failed", "crash", "pending", "backoff", "unhealthy", "rejected")):
            findings.append(line.strip())
    return list(dict.fromkeys(findings))[:10]


def _timeline(records: Iterable[RawContextRecord]) -> list[dict[str, Any]]:
    return [
        {
            "timestamp": record.created_at,
            "round": record.round_number,
            "event": f"{record.source_agent}: {record.command or 'N/A'}",
            "success": record.success,
        }
        for record in records
    ]

