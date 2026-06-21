from __future__ import annotations

from dataclasses import dataclass

from reward.verify import verify


def test_verify_without_assessment_fn_returns_unknown_recovery():
    traj = {"problem_id": "p1", "submission": {"root_cause": "rc"}}

    assert verify(traj) == {"recovered": None}


def test_verify_with_assessment_fn_returns_boolean_result():
    traj = {"problem_id": "p1", "submission": {"root_cause": "rc"}}

    out = verify(traj, assessment_fn=lambda problem_id, submission: "truthy")

    assert out == {"recovered": True}


@dataclass
class Submission:
    root_cause: str


@dataclass
class Trajectory:
    problem_id: str
    submission: Submission


def test_verify_supports_dataclass_trajectory_and_submission():
    seen: dict[str, object] = {}

    def assessment(problem_id: str, submission: dict) -> bool:
        seen["problem_id"] = problem_id
        seen["submission"] = submission
        return submission["root_cause"] == "rc"

    out = verify(Trajectory("p2", Submission("rc")), assessment_fn=assessment)

    assert out == {"recovered": True}
    assert seen == {"problem_id": "p2", "submission": {"root_cause": "rc"}}
