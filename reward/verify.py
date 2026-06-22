from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable

AssessmentFn = Callable[[str, dict[str, Any]], bool]


def _traj_get(traj: Any, key: str, default: Any = None) -> Any:
    if isinstance(traj, dict):
        return traj.get(key, default)
    return getattr(traj, key, default)


def _submission_to_dict(submission: Any) -> dict[str, Any]:
    if submission is None:
        return {}
    if isinstance(submission, dict):
        return submission
    if is_dataclass(submission):
        return asdict(submission)
    if hasattr(submission, "to_dict"):
        return submission.to_dict()
    if hasattr(submission, "__dict__"):
        return {
            key: value
            for key, value in vars(submission).items()
            if not key.startswith("_")
        }
    if hasattr(submission, "__slots__"):
        return {
            key: getattr(submission, key)
            for key in submission.__slots__
            if hasattr(submission, key) and not key.startswith("_")
        }
    return dict(submission)


def _default_results_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "res"


def _read_oracle_result(problem_id: str, results_dir: Path, model: str) -> bool | None:
    result_path = results_dir / model / f"{problem_id}.json"
    if not result_path.exists():
        return None

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None

    results = payload.get("results")
    if not isinstance(results, dict):
        return None

    success = results.get("success")
    if success is None:
        return None
    return bool(success)


def verify(
    traj: Any,
    assessment_fn: AssessmentFn | None = None,
    results_dir: str | Path | None = None,
    model_name: str | None = None,
) -> dict[str, bool | None]:
    if assessment_fn is not None:
        problem_id = str(_traj_get(traj, "problem_id", ""))
        submission = _submission_to_dict(_traj_get(traj, "submission", {}))
        recovered = bool(assessment_fn(problem_id, submission))
        return {"recovered": recovered}

    problem_id = str(_traj_get(traj, "problem_id", ""))
    base = Path(results_dir) if results_dir is not None else _default_results_dir()
    model = model_name or os.environ.get("AIOPS_MODEL", "default")

    recovered = _read_oracle_result(problem_id, base, model)
    if recovered is not None:
        return {"recovered": recovered}

    return {"recovered": None}
