from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import random

import numpy as np
import torch


@contextmanager
def isolated_policy(model=None):
    """Evaluation must not advance learning RNGs or leave policy modes changed."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    policy = getattr(model, "policy", None)
    modes = [(module, module.training) for module in policy.modules()] if policy is not None else []
    try:
        if policy is not None:
            policy.set_training_mode(False)
        yield
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def request_identity(request):
    payload = asdict(request)
    payload["completed"] = sorted(payload["completed"])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fixed_action(env, mask):
    """Required courses first, then course ID/action index; STOP only last."""
    courses = [int(i) for i in np.flatnonzero(mask) if i != env.stop_action]
    if courses:
        required = set(env.request.required)
        return min(courses, key=lambda i: (env.env.actions[i].course_id not in required,
                                           env.env.actions[i].course_id, i))
    return env.stop_action


def selection_key(summary):
    """Internal infinities rank unknown/no-success P worst; never serialized."""
    penalty = summary["preference_penalty_mean"]
    return (summary["completion_rate"], -float(penalty) if penalty is not None else -float("inf"))


def evaluate_all_requests(env, model=None, *, seed=0, max_steps=256):
    """Exactly one masked rollout per index, seeded seed + index, on a raw env.

    ``model=None`` selects the fixed baseline. All policies use the same default
    256-step budget. Request IDs supplied by the loader take precedence over a
    stable content hash. Success reflects environment outcomes, not independent
    academic certification; warnings and unavailable-course evidence are kept.
    """
    from .gym_env import SchedulingGymEnv
    if not isinstance(env, SchedulingGymEnv) or env.unwrapped is not env:
        raise ValueError("Evaluation requires an unwrapped SchedulingGymEnv")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    identities = getattr(env, "request_ids", None)
    if identities is not None and len(identities) != len(env.requests):
        raise ValueError("request_ids must cover every request")
    results = []
    with isolated_policy(model):
        for index, request in enumerate(env.requests):
            observation, info = env.reset(seed=seed + index, options={"request_index": index})
            episode_return, actions = 0.0, []
            terminated = truncated = False
            for _ in range(max_steps):
                mask = env.action_masks()
                action = (fixed_action(env, mask) if model is None else
                          int(np.asarray(model.predict(observation, action_masks=mask,
                                                       deterministic=True)[0]).item()))
                if not 0 <= action < len(mask) or not mask[action]:
                    raise ValueError("Evaluation policy selected a masked/invalid action")
                actions.append(action)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                if terminated or truncated:
                    break
            step_cap = not (terminated or truncated)
            success = bool(terminated and info.get("is_success") and not info.get("failed"))
            terminal = info.get("terminal_reward")
            penalty = info.get("preference_penalty")
            results.append({
                "request_id": str(identities[index]) if identities is not None else request_identity(request),
                "request_index": index, "seed": seed + index, "steps": len(actions),
                "actions": actions, "success": success, "completed": success,
                "failure": not success, "failed": not success,
                "dead_end": bool(info.get("dead_end", False)), "step_cap": step_cap,
                "terminated": bool(terminated), "truncated": bool(truncated),
                "terminal_reward": float(terminal) if terminal is not None else None,
                "terminal_return": float(episode_return), "reward": float(episode_return),
                "preference_penalty": float(penalty) if penalty is not None else None,
                "P": float(penalty) if penalty is not None else None,
                "warnings": list(info.get("warnings", ())),
                "unavailable_courses": info.get("unavailable_courses", {}),
                "masked_reasons": info.get("masked_reasons", {}),
            })
    count = len(results)
    completed = sum(row["completed"] for row in results)
    def mean(key, predicate=lambda row: True):
        values = [row[key] for row in results if predicate(row) and row[key] is not None]
        return float(np.mean(values)) if values else None
    mean_p = mean("P", lambda row: row["completed"])
    return {
        "episodes": count, "completed": completed, "failed": count - completed,
        "completion_rate": completed / count, "failure_rate": (count - completed) / count,
        "dead_ends": sum(row["dead_end"] for row in results),
        "step_caps": sum(row["step_cap"] for row in results),
        "mean_reward": mean("reward"), "terminal_reward_mean": mean("terminal_reward"),
        "success_terminal_reward_mean": mean("terminal_reward", lambda row: row["completed"]),
        "failure_terminal_reward_mean": mean("terminal_reward", lambda row: row["failed"]),
        "preference_penalty_mean": mean_p, "successful_mean_P": mean_p,
        "seed": seed, "max_steps": max_steps, "results": results,
        "episode_history": results,
    }
