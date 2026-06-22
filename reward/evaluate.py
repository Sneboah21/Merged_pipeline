# """This is the orchestrator for P3. Its job is to take one P1 trajectory, convert it with adapters.py, run reward() to get the weighted score, run verify() to get the recovery result, and return both together in one bundle."""

# from __future__ import annotations

# from pathlib import Path
# from typing import Any

# from .adapters import diagnosis_from_trajectory
# from .backend import make_judge_fn
# from .judge import JudgeFn, load_reward_config, reward
# from .verify import AssessmentFn, verify


# def evaluate_trajectory(
#     traj: Any,
#     judge_fn: JudgeFn | None = None,
#     assessment_fn: AssessmentFn | None = None,
#     config_path: str | Path | None = None,
# ) -> dict[str, Any]:
#     """Evaluate a P1 trajectory with reward and oracle verification hooks."""
#     diag = diagnosis_from_trajectory(traj)
#     judge = judge_fn
#     if judge is None:
#         config = load_reward_config(config_path)
#         judge = make_judge_fn(config["judge_model"])

#     reward_out = reward(diag, traj, judge_fn=judge, config_path=config_path)
#     verify_out = verify(traj, assessment_fn=assessment_fn)
#     return {
#         "diag": diag,
#         "reward": reward_out,
#         "verify": verify_out,
#     }



from __future__ import annotations

from pathlib import Path
from typing import Any

from .adapters import diagnosis_from_trajectory
from .backend import make_judge_fn
from .judge import JudgeFn, load_reward_config, reward
from .verify import AssessmentFn, verify


def evaluate_trajectory(
    traj: Any,
    judge_fn: JudgeFn | None = None,
    assessment_fn: AssessmentFn | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    diag = diagnosis_from_trajectory(traj)

    judge = judge_fn
    if judge is None:
        config = load_reward_config(config_path)
        judge = make_judge_fn(config["judge_model"])

    reward_out = reward(diag, traj, judge_fn=judge, config_path=config_path)
    verify_out = verify(traj, assessment_fn=assessment_fn)

    return {
        "diag": diag,
        "reward": reward_out,
        "verify": verify_out,
    }