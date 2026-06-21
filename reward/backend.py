from __future__ import annotations

from .judge import JudgeFn


def make_judge_fn(model_name: str) -> JudgeFn:
    """Return a judge callable for a configured model name."""
    if model_name == "qwen3":

        def _qwen3_stub(prompt: str) -> str:
            raise NotImplementedError("Wire qwen3 backend here.")

        return _qwen3_stub

    raise ValueError(f"Unknown judge model: {model_name}")
