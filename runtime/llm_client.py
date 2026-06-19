"""Swappable LLM client interface for the runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str, **kwargs) -> str:
        """Return model text for a prompt."""


@dataclass(slots=True)
class StubLLMClient:
    """Deterministic fallback used for local tests and dry runs."""

    response: str | None = None

    def generate(self, prompt: str, **kwargs) -> str:
        if self.response is not None:
            return self.response
        return (
            '{"summary":"Need more live cluster evidence before committing to a root cause.",'
            '"action":"Probe","target_namespace":null,'
            '"instruction":"kubectl get pods -A && kubectl get events -A --sort-by=.lastTimestamp",'
            '"confidence":0.35}'
        )

