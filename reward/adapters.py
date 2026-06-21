from __future__ import annotations

import json
from typing import Any


_MISSING = object()


def _traj_get(traj: Any, key: str, default: Any = None) -> Any:
    if isinstance(traj, dict):
        return traj.get(key, default)
    return getattr(traj, key, default)


def diagnosis_from_trajectory(traj: Any) -> str:
    """Return the reward diagnosis payload derived from a P1 trajectory."""
    submission = _traj_get(traj, "submission", _MISSING)
    if submission is _MISSING or submission is None:
        return ""
    return json.dumps(submission, default=str)
