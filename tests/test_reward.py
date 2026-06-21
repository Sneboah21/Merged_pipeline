from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from reward.adapters import diagnosis_from_trajectory
from reward.evaluate import evaluate_trajectory


def constant_judge(prompt: str) -> str:
    return '{"score": 10, "reason": "ok"}'


def test_diagnosis_from_trajectory_returns_json_string_from_submission():
    traj = {
        "problem_id": "p1",
        "submission": {
            "root_cause": "api pod crashloop",
            "components": ["api"],
            "confidence": 0.9,
        },
    }

    diag = diagnosis_from_trajectory(traj)

    assert json.loads(diag) == traj["submission"]


def test_evaluate_trajectory_bundles_diag_reward_and_verify_for_dict():
    traj = {
        "problem_id": "p1",
        "steps": [],
        "submission": {"root_cause": "bad config", "components": ["api"]},
        "outcome": None,
    }

    out = evaluate_trajectory(
        traj,
        judge_fn=constant_judge,
        assessment_fn=lambda problem_id, submission: problem_id == "p1",
    )

    assert json.loads(out["diag"]) == traj["submission"]
    assert out["reward"] == {"R": 1.0, "RR": None, "CC": None, "hacked": None}
    assert out["verify"] == {"recovered": True}


@dataclass
class ObjectTrajectory:
    problem_id: str
    submission: dict[str, Any]
    steps: list[Any]
    outcome: Any = None


def test_evaluate_trajectory_works_with_object_trajectory():
    traj = ObjectTrajectory(
        problem_id="p2",
        submission={"root_cause": "dns outage", "components": ["dns"]},
        steps=[],
    )

    out = evaluate_trajectory(
        traj,
        judge_fn=constant_judge,
        assessment_fn=lambda problem_id, submission: False,
    )

    assert json.loads(out["diag"]) == traj.submission
    assert out["reward"]["R"] == 1.0
    assert out["verify"] == {"recovered": False}


def test_evaluate_trajectory_uses_provided_judge_without_backend_wiring():
    prompts: list[str] = []

    def recording_judge(prompt: str) -> str:
        prompts.append(prompt)
        return '{"score": 8, "reason": "ok"}'

    out = evaluate_trajectory(
        {"problem_id": "p3", "submission": {"root_cause": "rc"}},
        judge_fn=recording_judge,
    )

    assert len(prompts) == 5
    assert out["verify"] == {"recovered": None}
