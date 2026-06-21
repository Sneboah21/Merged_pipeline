from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import yaml

from .dims import format_score, llm_judge


JudgeFn = Callable[[str], str]

DEFAULT_WEIGHTS = {
    "format": 0.10,
    "summary": 0.15,
    "action": 0.10,
    "ctx_instruction": 0.30,
    "ctx_namespace": 0.30,
    "confidence": 0.05,
}

DEFAULT_PARSE_FAIL_PENALTY = 0.09
DEFAULT_JUDGE_MODEL = "qwen3"

LLM_DIMS = (
    "summary",
    "action",
    "ctx_instruction",
    "ctx_namespace",
    "confidence",
)


def _default_config_path() -> Path:
    return Path(__file__).resolve().parent / "reward_config.yaml"


def load_reward_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else _default_config_path()
    if not path.exists():
        return {
            "weights": DEFAULT_WEIGHTS.copy(),
            "parse_fail_penalty": DEFAULT_PARSE_FAIL_PENALTY,
            "judge_model": DEFAULT_JUDGE_MODEL,
        }

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    weights = {**DEFAULT_WEIGHTS, **(data.get("weights") or {})}
    parse_fail_penalty = float(
        data.get("parse_fail_penalty", DEFAULT_PARSE_FAIL_PENALTY)
    )
    judge_model = str(data.get("judge_model", DEFAULT_JUDGE_MODEL))

    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("reward_config.yaml weights must sum to 1.0")

    return {
        "weights": weights,
        "parse_fail_penalty": parse_fail_penalty,
        "judge_model": judge_model,
    }


def reward(
    diag: Any,
    traj: Any,
    judge_fn: JudgeFn,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_reward_config(config_path)
    weights: dict[str, float] = config["weights"]
    parse_fail_penalty: float = config["parse_fail_penalty"]

    scores: dict[str, float] = {}
    scores["format"] = float(format_score(diag))

    if scores["format"] == 0:
        return {
            "R": parse_fail_penalty,
            "RR": None,
            "CC": None,
            "hacked": None,
        }

    for dim in LLM_DIMS:
        scores[dim] = float(llm_judge(dim, diag, traj, judge_fn=judge_fn))

    total = sum(weights[d] * (scores[d] / 10.0) for d in weights)

    return {
        "R": total,
        "RR": None,
        "CC": None,
        "hacked": None,
    }
