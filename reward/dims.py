from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable


JudgeFn = Callable[[str], str]

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return str(obj)


def _extract_json_blocks(text: str) -> list[str]:
    decoder = json.JSONDecoder()
    blocks: list[str] = []
    idx = 0
    while idx < len(text):
        match = re.search(r"[{\[]", text[idx:])
        if not match:
            break
        start = idx + match.start()
        try:
            _, end = decoder.raw_decode(text[start:])
            blocks.append(text[start : start + end])
            idx = start + end
        except json.JSONDecodeError:
            idx = start + 1
    return blocks


def format_score(diag: str) -> int:
    text = (diag or "").strip()
    if not text:
        return 0

    blocks = _extract_json_blocks(text)
    if not blocks:
        return 0
    if len(blocks) > 1:
        return 5

    try:
        json.loads(blocks[0])
        return 10
    except json.JSONDecodeError:
        return 0


def load_prompt(dim: str) -> str:
    path = PROMPT_DIR / f"{dim}.txt"
    if not path.exists():
        return (
            f"You are grading the '{dim}' dimension from 0 to 10.\n"
            "Return JSON only: {\"score\": <0-10>, \"reason\": \"brief\"}."
        )
    return path.read_text(encoding="utf-8")


def build_dim_prompt(dim: str, diag: Any, traj: Any) -> str:
    template = load_prompt(dim)
    diag_text = diag if isinstance(diag, str) else json.dumps(_to_jsonable(diag), default=str, indent=2)
    traj_text = json.dumps(_to_jsonable(traj), default=str, indent=2)
    return (
        f"{template}\n\n"
        f"DIAGNOSIS:\n{diag_text}\n\n"
        f"TRAJECTORY:\n{traj_text}\n"
    )


def parse_judge_score(text: str) -> float:
    text = text.strip()
    try:
        payload = json.loads(text)
        score = float(payload["score"])
        return max(0.0, min(10.0, score))
    except Exception:
        pass

    match = re.search(r"(?<!\d)(10(?:\.0+)?|[0-9](?:\.\d+)?)(?!\d)", text)
    if not match:
        raise ValueError(f"Could not parse judge score from: {text}")
    score = float(match.group(1))
    return max(0.0, min(10.0, score))


def llm_judge(
    dim: str,
    diag: Any,
    traj: Any,
    judge_fn: JudgeFn,
) -> float:
    prompt = build_dim_prompt(dim, diag, traj)
    response = judge_fn(prompt)
    return parse_judge_score(response)