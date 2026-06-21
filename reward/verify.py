from __future__ import annotations

from dataclasses import asdict, is_dataclass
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


def verify(
    traj: Any,
    assessment_fn: AssessmentFn | None = None,
) -> dict[str, bool | None]:
    """Verify recovery with an injected oracle, or report unknown without one."""
    if assessment_fn is None:
        return {"recovered": None}

    problem_id = str(_traj_get(traj, "problem_id", ""))
    submission = _submission_to_dict(_traj_get(traj, "submission", {}))
    recovered = bool(assessment_fn(problem_id, submission))
    return {"recovered": recovered}
