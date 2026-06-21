# Reward Folder README

This document explains what each file in the `reward/` folder does and how the files work together with the P1 runtime trajectory.

## Purpose of the `reward/` folder

The `reward/` package is the Phase 0 P3 evaluation layer. It takes a trajectory produced by the P1 runtime loop, derives a diagnosis payload from that trajectory, computes the AOI-style judge reward, and performs outcome verification through an injected assessment hook when available.[cite:1][cite:61]

In short, P1 produces the trajectory, and `reward/` evaluates that trajectory for training and analysis.[cite:1][cite:61]

## How the flow works

1. P1 runtime returns a trajectory containing `problem_id`, `steps`, `submission`, and `outcome`.[cite:1]
2. `adapters.py` converts the trajectory's final submission into the diagnosis payload used by the reward judge.
3. `evaluate.py` acts as the entrypoint for P3 evaluation.
4. `judge.py` computes the weighted AOI reward from six dimensions.[cite:61]
5. `verify.py` checks recovery using an injected assessment function, or returns unknown when no oracle is wired yet.[cite:61]
6. `backend.py` selects the judge backend function based on the configured model.
7. `dims.py` contains the scoring helpers and prompt-loading logic used by `judge.py`.[cite:61]

## File-by-file explanation

### `verify.py`

`verify.py` is the outcome verification module. Its job is to read a trajectory, extract `problem_id` and `submission`, and return whether the task was recovered according to an injected assessment function.[cite:61]

At the moment, if no oracle or `assessment_fn` is supplied, it should return `{"recovered": None}` so the package can still run without the real AIOpsLab assessment backend.

### `judge.py`

`judge.py` is the final reward combiner. It loads weights and settings from `reward_config.yaml`, computes the format score first, applies the hard parse-failure penalty when needed, and otherwise computes the weighted reward across all six AOI dimensions.[cite:61]

This file is responsible for returning the Phase 0 reward object in the form:

```python
{"R": ..., "RR": None, "CC": None, "hacked": None}
```

### `dims.py`

`dims.py` contains the lower-level scoring utilities used by `judge.py`. It implements the rule-based `format_score`, loads dimension prompts from the `prompts/` folder, builds the prompt text that includes diagnosis plus trajectory, and parses the score returned by the judge model.[cite:61]

In simple terms, `dims.py` does the detailed per-dimension scoring work, while `judge.py` combines those scores into one final reward.

### `adapters.py`

`adapters.py` is the translation layer between P1 and P3. Its job is to take a trajectory object or dictionary from P1 and convert the final `submission` into the diagnosis payload string expected by `reward()`.

This exists because P1 naturally outputs a trajectory, while `judge.py` still expects a separate `diag` input in addition to the trajectory.[cite:1][cite:61]

### `backend.py`

`backend.py` is the model-backend selector. It reads a configured judge model name, such as `qwen3`, and returns the callable that will actually send prompts to that model.

Right now, this file can be a stub if the real model backend is not wired yet. Once a real local or remote Qwen3 endpoint is available, `backend.py` becomes the place where that integration should live.

### `evaluate.py`

`evaluate.py` is the main orchestration entrypoint for the reward package. It takes a trajectory, derives the diagnosis using `adapters.py`, selects a judge function if one was not passed explicitly, runs `judge.py` to compute reward, runs `verify.py` to compute recovery, and returns one bundled result.

This is the cleanest file to call when evaluating a P1 trajectory end-to-end.

### `reward_config.yaml`

`reward_config.yaml` stores the configurable values used by `judge.py`: the six AOI weights, the parse-fail penalty, and the judge model name.[cite:61]

This file keeps the reward settings outside code so model choice and weighting can be changed without rewriting logic.

### `__init__.py`

If present, `__init__.py` exposes the top-level public API of the package, typically things like `evaluate_trajectory`, `reward`, and `verify`.

It is not part of the AOI paper spec directly, but it makes the package easier to import and use from training or evaluation scripts.

## Prompts folder

The `prompts/` folder contains one text prompt per LLM-judged reward dimension. These files are loaded by `dims.py` and turned into full prompts by appending the diagnosis and trajectory context.[cite:61]

Each prompt file tells the model how to judge one specific aspect of the diagnosis. The expected response format is JSON with a numeric `score` and a short `reason`.

### `prompts/summary.txt`

This prompt asks the judge model to score the **summary** dimension. It should assess whether the diagnosis summary correctly identifies the fault, mentions the important errors or components, and remains concise but informative.[cite:61]

### `prompts/action.txt`

This prompt asks the judge model to score the **action** dimension. It evaluates whether the chosen action in the trajectory is appropriate given the evidence and diagnostic state.[cite:61]

### `prompts/ctx_instruction.txt`

This prompt asks the judge model to score the **context-instruction** dimension. It checks whether the reasoning or instruction is properly grounded in the observed context and whether it is likely to advance diagnosis or repair.[cite:61]

### `prompts/ctx_namespace.txt`

This prompt asks the judge model to score the **context-namespace** dimension. It evaluates whether the targeted namespace, resources, or components are the correct ones for the diagnosed issue.[cite:61]

### `prompts/confidence.txt`

This prompt asks the judge model to score the **confidence** dimension. It checks whether the confidence level is calibrated to the amount and quality of evidence present in the trajectory.[cite:61]

## Practical call order

A typical call path looks like this:

```python
from reward.evaluate import evaluate_trajectory

result = evaluate_trajectory(traj, judge_fn=stub_or_real_judge, assessment_fn=oracle_or_none)
```

Inside that call:

- `adapters.py` derives `diag` from `traj.submission`
- `judge.py` computes `R`
- `verify.py` computes `recovered`
- `evaluate.py` returns the combined result

## Relationship to P1

The P1 runtime is responsible for generating the trajectory through the Observer–Probe–Executor–Compressor loop and returning a final `submission` inside the trajectory object.[cite:1] The `reward/` folder does not run the incident loop itself; it only consumes the resulting trajectory and evaluates it afterward.[cite:1][cite:61]

That means the boundary is simple:

- P1 = produce trajectory
- P3 `reward/` = evaluate trajectory

## Current limitations

At Phase 0, `RR`, `CC`, and `hacked` remain stubbed as `None`, because the current task is only the AOI 6-dimension judge reward plus the verification hook.[cite:61]

Also, if the real AIOpsLab oracle and real Qwen3 backend are not yet wired, `verify.py` and `backend.py` should operate in placeholder mode until those integrations are added.
