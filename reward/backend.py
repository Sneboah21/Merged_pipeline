from __future__ import annotations

import os
import requests

from .judge import JudgeFn


def make_judge_fn(model_name: str) -> JudgeFn:
    """Return a judge callable for a configured model name."""

    if model_name == "qwen3":
        def _qwen3_stub(prompt: str) -> str:
            raise NotImplementedError("Wire qwen3 backend here.")
        return _qwen3_stub

    if model_name == "openrouter_claude":
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("API_KEY")
        api_base = os.environ.get("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")
        remote_model = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")

        if not api_key:
            raise ValueError("Missing OPENROUTER_API_KEY (or API_KEY) in environment.")

        def _openrouter_judge(prompt: str) -> str:
            response = requests.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": remote_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                },
                timeout=90,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

        return _openrouter_judge

    raise ValueError(f"Unknown judge model: {model_name}")