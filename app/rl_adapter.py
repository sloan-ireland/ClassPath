from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
import json
from numbers import Integral
import os
from pathlib import Path
from typing import Callable

from app.planning import PlanningInput, Schedule
from app.rl_data import copy_catalog


def make_hook(spec):
    """Explicit local factory config {factory: 'module:name', kwargs: {...}}.

    Importing user-specified hooks executes their code; default module import
    and inference with BasicEncoder never import live backend/LLM modules.
    """
    if spec is None:
        return None
    if spec.get("requires_configuration") or not isinstance(spec.get("kwargs", {}), dict):
        raise ValueError("Component requires explicit factory kwargs before reconstruction")
    module, name = spec["factory"].split(":", 1)
    return getattr(import_module(module), name)(**spec.get("kwargs", {}))


def encoder_metadata(spec=None):
    """Canonical built-in reconstruction settings; BasicEncoder stays explicit.

    The scheduling fingerprint binds feature order/normalization as well as
    shapes. Import stays lazy so importing this backend needs no PPO packages.
    """
    spec = deepcopy(spec) if spec is not None else {
        "factory": "app.rl.encoders:SchedulingEncoder", "kwargs": {}}
    if spec.get("factory") == "app.rl.encoders:SchedulingEncoder":
        from app.rl.encoders import SchedulingEncoder
        encoder = SchedulingEncoder(**spec.get("kwargs", {}))
        fingerprint = encoder.fingerprint
        if spec.get("fingerprint", fingerprint) != fingerprint:
            raise ValueError("Scheduling encoder fingerprint differs from checkpoint metadata")
        return {"factory": spec["factory"], "kwargs": {
            "max_meetings": encoder.max_meetings, "credit_scale": encoder.credit_scale},
            "fingerprint": fingerprint}
    return spec


def metadata_path(checkpoint: str | Path) -> Path:
    checkpoint = Path(checkpoint).resolve()
    sidecar = checkpoint.with_suffix(".metadata.json")
    if sidecar.exists():
        return sidecar
    for parent in (checkpoint.parent, checkpoint.parent.parent):
        candidate = parent / "inference.json"
        if candidate.exists():
            return candidate
    raise ValueError(f"Missing inference metadata for {checkpoint}")


def read_metadata(checkpoint: str | Path) -> dict:
    metadata = json.loads(metadata_path(checkpoint).read_text(encoding="utf-8-sig"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported inference metadata version")
    capacity = metadata.get("capacity")
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise ValueError("Checkpoint metadata requires a nonnegative integer capacity")
    if not isinstance(metadata.get("encoder"), dict) or "factory" not in metadata["encoder"]:
        raise ValueError("Checkpoint metadata must identify the encoder factory and kwargs")
    for spec in (metadata["encoder"], metadata.get("reward_hook")):
        if spec and (spec.get("requires_configuration") or ":" not in spec.get("factory", "")
                     or not isinstance(spec.get("kwargs", {}), dict)):
            raise ValueError("Checkpoint component requires explicit factory and constructor kwargs")
    encoder_metadata(metadata["encoder"])  # Reject same-shape semantic changes.
    from app.rl.rewards import normalize_preference_weights
    metadata["preference_weights"] = normalize_preference_weights(metadata.get("preference_weights"))
    return metadata


@dataclass(frozen=True)
class PlannerConfig:
    checkpoint: str | Path | None = None
    capacity: int | None = None
    max_rollouts: int = 12
    max_steps: int = 256
    seed: int = 0
    deterministic: bool = False
    encoder: dict | None = None
    reward_hook: dict | None = None
    acceptance: Callable | None = None
    preference_score: Callable | None = None
    preference_weights: dict | None = None

    def __post_init__(self):
        for key in ("max_rollouts", "max_steps"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")


def _default_acceptance(schedule, request, catalog, info):
    """Prototype completion only; independent final validation is still required."""
    return bool(info.get("is_success")), {"status": "provisional", "final_validity": "unconfirmed"}


def flatten_schedule(schedule: Schedule) -> dict:
    return {**schedule.to_dict(), "sections": [
        {"course": selection.course_id, "section": str(sid)}
        for selection in schedule.selections for sid in selection.section_ids
    ], "acceptance": "provisional", "final_validity": "unconfirmed"}


def plan_with_config(request, courses, top_k=3, *, config: PlannerConfig, model=None,
                     env_factory=None) -> dict:
    """Bounded independent episodes; injectable model/env enable offline tests.

    acceptance(schedule,request,catalog,terminal_info) -> (bool,report)
    preference_score(schedule,request,catalog) -> finite float (higher first).
    Without a score hook, preserve discovery order. Hooks do not change the
    report's provisional status; the evaluator remains independent.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    report = {"planner": "maskable_ppo", "acceptance": "provisional",
              "final_validity": "unconfirmed", "rollouts": 0, "duplicates": 0,
              "failures": 0, "step_limits": 0, "rejected": 0, "outcomes": [],
              "max_rollouts": config.max_rollouts, "max_steps": config.max_steps,
              "limitations": ["Completion follows provisional environment rules, not final academic validity.",
                  "Unknown academic/time evidence remains in the input; warnings must be reviewed.",
                  "Component coverage does not verify registration links."]}
    if top_k == 0:
        return {"schedules": [], "report": report}
    request = deepcopy(request if isinstance(request, PlanningInput) else PlanningInput.from_request(request))
    catalog = copy_catalog(courses)
    checkpoint = config.checkpoint or os.environ.get("CLASSPATH_RL_CHECKPOINT")
    metadata = read_metadata(checkpoint) if checkpoint else None
    if metadata and config.capacity is not None and metadata["capacity"] != config.capacity:
        raise ValueError("Configured capacity differs from checkpoint metadata")
    if metadata and config.encoder is not None and encoder_metadata(metadata["encoder"]) != encoder_metadata(config.encoder):
        raise ValueError("Configured encoder differs from checkpoint metadata")
    from app.rl.rewards import normalize_preference_weights
    weights = normalize_preference_weights((metadata or {}).get("preference_weights", config.preference_weights))
    if metadata and config.preference_weights is not None and weights != normalize_preference_weights(config.preference_weights):
        raise ValueError("Configured preference weights differ from checkpoint metadata")
    capacity = metadata["capacity"] if metadata else config.capacity
    if capacity is None:
        raise ValueError("Provide checkpoint metadata or explicit capacity with an injected model")
    encoder_spec = encoder_metadata((metadata or {}).get("encoder", config.encoder))
    reward_spec = (metadata or {}).get("reward_hook", config.reward_hook)
    if env_factory is None:
        from app.rl.gym_env import SchedulingGymEnv
        env_factory = SchedulingGymEnv
    env = env_factory({request.term: catalog}, [request], capacity=capacity,
                      encoder=make_hook(encoder_spec), reward_hook=make_hook(reward_spec),
                      preference_weights=weights)
    try:
        if model is None:
            if not checkpoint:
                raise ValueError("Set CLASSPATH_RL_CHECKPOINT or use an explicitly configured planner")
            from app.rl.training import load_model
            model = load_model(checkpoint, env=env, device="cpu")
        if hasattr(model, "set_random_seed"):
            model.set_random_seed(config.seed)
        results, seen = [], set()
        accept = config.acceptance or _default_acceptance
        for rollout in range(config.max_rollouts):
            if len(results) >= top_k:
                break
            observation, info = env.reset(seed=config.seed + rollout, options={"request_index": 0})
            report["rollouts"] += 1
            done = False
            successful_stop = False
            for _ in range(config.max_steps):
                action, _ = model.predict(observation, action_masks=env.action_masks(), deterministic=config.deterministic)
                observation, _, terminated, truncated, info = env.step(int(action))
                if terminated or truncated:
                    done = True
                    successful_stop = bool(terminated and not truncated and int(action) == env.stop_action
                        and info.get("is_success") and info.get("requirements_satisfied")
                        and not info.get("failed"))
                    break
            report["outcomes"].append({"rollout": rollout, "ended": done, "successful_stop": successful_stop,
                **{key: deepcopy(info.get(key)) for key in ("is_success", "failed", "warnings",
                    "missing_required", "minimum_credit_shortfall", "unavailable_courses", "masked_reasons")}})
            if not done:
                report["step_limits"] += 1
                continue
            if not successful_stop:
                report["failures"] += 1
                continue
            schedule = env.schedule()
            key = tuple(sorted((s.course_id, tuple(sorted(s.section_ids))) for s in schedule.selections))
            if key in seen:
                report["duplicates"] += 1
                continue
            seen.add(key)
            accepted, acceptance_report = accept(schedule, deepcopy(request), deepcopy(catalog), deepcopy(info))
            if not accepted:
                report["rejected"] += 1
                continue
            output = flatten_schedule(schedule)
            output["acceptance_report"] = acceptance_report
            output["warnings"] = list(dict.fromkeys([*schedule.warnings, *info.get("warnings", ())]))
            if config.preference_score:
                import math
                score = float(config.preference_score(schedule, deepcopy(request), deepcopy(catalog)))
                if not math.isfinite(score):
                    raise ValueError("Preference score must be finite")
                output["preference_score"] = score
            results.append(output)
        if config.preference_score:
            results.sort(key=lambda result: result["preference_score"], reverse=True)
        report["schedules_returned"] = len(results)
        return {"schedules": results, "report": report}
    finally:
        env.close()


def configured_planner(config: PlannerConfig):
    def planner(request, courses, top_k=3):
        return plan_with_config(request, courses, top_k, config=config)
    return planner


def rl_planner(request, courses, top_k=3):
    """Ada-compatible entry point; checkpoint comes from CLASSPATH_RL_CHECKPOINT."""
    return plan_with_config(request, courses, top_k, config=PlannerConfig())
