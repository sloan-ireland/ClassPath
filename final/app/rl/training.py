from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import hashlib
from importlib.metadata import version
import json
import inspect
import math
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from gymnasium import spaces
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from .encoders import BasicEncoder, SchedulingEncoder
from .policies import CompactSchedulingPolicy, is_scheduling_space
from .rewards import normalize_preference_weights
from .validation import evaluate_all_requests, selection_key, request_identity


@dataclass(frozen=True)
class TrainingConfig:
    total_timesteps: int = 20000
    output_dir: str | Path = "runs/rl"
    seed: int = 0
    learning_rate: float = 0.0003
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    device: str = "cpu"
    net_arch: tuple[int, ...] = (64, 64)
    policy: str | None = None
    eval_freq: int = 5000
    n_eval_episodes: int = 100  # Legacy input only: evaluation always covers the full pool.
    checkpoint_freq: int = 10000
    verbose: int = 0

    def __post_init__(self):
        for name in ("total_timesteps", "n_steps", "batch_size", "n_epochs", "eval_freq",
                     "n_eval_episodes", "checkpoint_freq"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_steps < 2 or self.batch_size < 2:
            raise ValueError("n_steps and batch_size must be at least 2")
        if self.n_steps % self.batch_size:
            raise ValueError("batch_size must divide n_steps for a single environment")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or not 0 <= self.seed < 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 2**32 - 2]")
        if not self.net_arch or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in self.net_arch):
            raise ValueError("net_arch must contain positive integer layer widths")
        for name in ("learning_rate", "clip_range"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gamma", "gae_lambda"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not math.isfinite(self.ent_coef) or self.ent_coef < 0:
            raise ValueError("ent_coef must be finite and nonnegative")


@dataclass
class TrainingResult:
    model: MaskablePPO
    metrics: dict[str, Any]
    model_path: Path


def _model_kwargs(config: TrainingConfig) -> dict:
    return {name: getattr(config, name) for name in (
        "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
        "clip_range", "ent_coef", "device", "seed", "verbose",
    )} | {
        "policy_kwargs": {"net_arch": list(config.net_arch)},
        "tensorboard_log": str(Path(config.output_dir) / "tensorboard"),
    }


def initialize_model(env, config: TrainingConfig) -> MaskablePPO:
    """Initialize only; does not learn or create output files."""
    policy = _policy_for(env, config)
    model = MaskablePPO(policy, env, **_model_kwargs(config))
    model._classpath_env_signature = _environment_signature(env)
    model._classpath_inference_metadata = _inference_metadata(env)
    return model


def _policy_for(env, config):
    if is_scheduling_space(env.observation_space):
        if config.policy not in (None, "CompactSchedulingPolicy"):
            raise ValueError("SchedulingEncoder requires CompactSchedulingPolicy shared candidate scoring")
        return CompactSchedulingPolicy
    return config.policy or ("MultiInputPolicy" if isinstance(env.observation_space, spaces.Dict) else "MlpPolicy")


def load_model(checkpoint: str | Path, env=None, *, device: str = "cpu") -> MaskablePPO:
    """Load for inference or continued learning, optionally checking env spaces."""
    model = MaskablePPO.load(str(checkpoint), env=env, device=device)
    _validate_checkpoint(model, checkpoint, env)
    return model


def _terminal_outcome(info, reward=None):
    """Keep core terminal reward separate from the hook-adjusted episode return."""
    terminal = info.get("terminal_reward", info.get("base_reward", reward))
    penalty = info.get("preference_penalty")
    return {"completed": bool(info.get("is_success", False)),
            "failed": bool(info.get("failed", False)),
            "terminal_reward": float(terminal) if terminal is not None else None,
            "preference_penalty": float(penalty) if penalty is not None else None}


def _outcome_metrics(outcomes):
    def mean(key, predicate=lambda e: True):
        values = [e[key] for e in outcomes if predicate(e) and e.get(key) is not None]
        return float(np.mean(values)) if values else None
    return {"terminal_reward_mean": mean("terminal_reward"),
            "success_terminal_reward_mean": mean("terminal_reward", lambda e: e["completed"]),
            "failure_terminal_reward_mean": mean("terminal_reward", lambda e: e["failed"]),
            "preference_penalty_mean": mean("preference_penalty", lambda e: e["completed"] and not e["failed"])}


def _log_outcome_metrics(logger, prefix, outcomes):
    for name, value in _outcome_metrics(outcomes).items():
        if value is not None:
            logger.record(f"{prefix}/{name}", value)


class EpisodeMetricsCallback(BaseCallback):
    """Track terminal outcomes from infos without performing extra env steps."""

    def __init__(self, output_dir=None, session_id=None):
        super().__init__()
        self.episodes: list[dict] = []
        self.started = 0.0
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.session_id = session_id

    def _on_training_start(self):
        self.started = perf_counter()

    def _learning_snapshot(self):
        if self.output_dir is not None:
            values = {key: float(value) for key, value in self.logger.name_to_value.items()
                      if key.startswith("train/") and isinstance(value, (int, float, np.number))
                      and math.isfinite(float(value))}
            _append_jsonl(self.output_dir / "learning_curves.jsonl",
                          {"type": "learning", "session_id": self.session_id,
                           "timesteps": int(self.model.num_timesteps), **values})

    def _on_rollout_start(self):
        self._learning_snapshot()

    def _on_training_end(self):
        self._learning_snapshot()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            episode = info.get("episode", {})
            self.episodes.append({
                "timesteps": self.num_timesteps,
                "session_id": self.session_id,
                "reward": float(episode.get("r", 0.0)),
                "length": int(episode.get("l", 0)),
                **_terminal_outcome(info),
            })
            if self.output_dir is not None:
                _append_jsonl(self.output_dir / "learning_curves.jsonl",
                              {"type": "episode", **self.episodes[-1]})
        if self.episodes:
            recent = self.episodes[-100:]
            self.logger.record("schedules/completion_rate", np.mean([e["completed"] for e in recent]))
            self.logger.record("schedules/failure_rate", np.mean([e["failed"] for e in recent]))
            self.logger.record("schedules/episode_reward_mean", np.mean([e["reward"] for e in recent]))
            _log_outcome_metrics(self.logger, "schedules", recent)
        self.logger.record("time/runtime_seconds", perf_counter() - self.started)
        return True


class ValidationCallback(BaseCallback):
    """Full-pool evaluation and persistent lexicographic checkpoint selection."""

    def __init__(self, env, *, output_dir=None, eval_freq=5000, seed=0,
                 compatibility=None, session_id=None, verbose=0, **legacy):
        super().__init__(verbose)
        self.env = env.unwrapped
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.eval_freq, self.seed = eval_freq, seed
        self.compatibility = compatibility
        self.session_id = session_id
        self.outcomes: list[dict] = []
        self.best = None
        if self.output_dir is not None:
            path = self.output_dir / "best" / "best.json"
            if path.exists():
                self.best = json.loads(path.read_text(encoding="utf-8"))
                if self.best.get("compatibility") != compatibility:
                    raise ValueError("Existing best checkpoint data/encoder/reward compatibility differs")
                if not (path.parent / "best_model.zip").exists():
                    raise ValueError("Existing best results have no best model checkpoint")

    def consider(self, summary, *, source="trained"):
        candidate = {**summary, "source": source, "compatibility": self.compatibility}
        if self.best is None or selection_key(candidate) > selection_key(self.best):
            self.best = candidate
            if self.output_dir is not None:
                root = self.output_dir / "best"
                root.mkdir(parents=True, exist_ok=True)
                _save_checkpoint(self.model, root / "best_model.zip")
                _write_json(root / "best.json", candidate)
            return True
        return False

    def evaluate(self, *, final=False):
        summary = {**evaluate_all_requests(self.env, self.model, seed=self.seed),
                   "timesteps": int(self.model.num_timesteps), "final": final,
                   "session_id": self.session_id}
        self.outcomes.append(summary)
        self.consider(summary)
        if self.output_dir is not None:
            _append_jsonl(self.output_dir / "validation_results.jsonl", summary)
            snapshots = self.output_dir / "validation"
            snapshots.mkdir(parents=True, exist_ok=True)
            _write_json(_unused_path(snapshots / f"evaluation_{summary['timesteps']}.json"), summary)
        if hasattr(self.model, "_logger") or hasattr(self.model, "logger"):
            self.logger.record("eval/completion_rate", summary["completion_rate"])
            self.logger.record("eval/failure_rate", summary["failure_rate"])
            _log_outcome_metrics(self.logger, "eval", summary["results"])
            self.logger.dump(summary["timesteps"])
        return summary

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            self.evaluate()
        return True

    def _on_training_end(self):
        # Also evaluate after the last optimizer update, even at a cycle boundary.
        self.evaluate(final=True)


class InferenceCheckpointCallback(BaseCallback):
    def __init__(self, output_dir, save_freq=10000):
        super().__init__()
        self.output_dir, self.save_freq = Path(output_dir), save_freq

    def _on_step(self):
        if self.num_timesteps % self.save_freq == 0:
            root = self.output_dir / "checkpoints"
            root.mkdir(parents=True, exist_ok=True)
            _save_checkpoint(self.model, _unused_path(root / f"ppo_{self.num_timesteps}_steps.zip"))
        return True


def _write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def _append_jsonl(path, payload):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, default=str, allow_nan=False) + "\n")


def _unused_path(path):
    candidate, index = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        index += 1
    return candidate


def _save_checkpoint(model, path):
    model.save(str(path))
    _write_json(path.with_suffix(".metadata.json"), model._classpath_inference_metadata)


def _component_name(component) -> str | None:
    if component is None:
        return None
    return f"{getattr(component, '__module__', type(component).__module__)}." + getattr(
        component, "__qualname__", type(component).__qualname__)


def _component_signature(component):
    """Identify type and observable JSON constructor settings, excluding counters.

    Arbitrary hidden/global callable state cannot be inferred. Explicit CLI
    reconstruction metadata remains authoritative for custom factory kwargs.
    """
    if component is None:
        return None
    parameters = {}
    if not inspect.isfunction(component):
        try:
            names = inspect.signature(type(component)).parameters
        except (TypeError, ValueError):
            names = ()
        for name in names:
            if not hasattr(component, name):
                continue
            try:
                parameters[name] = json.loads(json.dumps(getattr(component, name), allow_nan=False))
            except (TypeError, ValueError):
                pass
    result = {"component": _component_name(component), "parameters": parameters}
    if hasattr(component, "fingerprint"):
        result["fingerprint"] = component.fingerprint
    return result


def _environment_signature(env):
    if env is None:
        return None
    core = env.unwrapped
    if not hasattr(core, "encoder"):
        return None
    return {"capacity": getattr(core, "capacity", None),
            "preference_weights": normalize_preference_weights(getattr(core, "preference_weights", None)),
            "encoder": _component_signature(core.encoder),
            "reward_hook": _component_signature(getattr(core, "reward_hook", None))}


def _with_default_weights(metadata):
    return {**metadata, "preference_weights": normalize_preference_weights(metadata.get("preference_weights"))}


def _validate_checkpoint(model, checkpoint, env=None):
    expected = getattr(model, "_classpath_env_signature", None)
    if env is not None and expected is not None and _with_default_weights(expected) != _environment_signature(env):
        raise ValueError("Checkpoint encoder/reward configuration differs from the environment")
    expected_meta = getattr(model, "_classpath_inference_metadata", None)
    if expected_meta is None:
        return  # Existing SB3 checkpoints still load using their Gym space checks.
    path = Path(checkpoint)
    for metadata_path in (path.with_suffix(".metadata.json"),
                          path.parent / "inference.json", path.parent.parent / "inference.json"):
        if metadata_path.exists():
            actual = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
            actual, saved = _with_default_weights(actual), _with_default_weights(expected_meta)
            if any(actual.get(key) != saved.get(key) for key in (
                "schema_version", "capacity", "encoder", "reward_hook", "preference_weights", "data_fingerprint")):
                raise ValueError("Checkpoint inference metadata differs from the saved model configuration")
            break


def _inference_metadata(env):
    from app.rl_adapter import encoder_metadata
    encoder = getattr(env.unwrapped, "encoder", None)
    reward_hook = getattr(env.unwrapped, "reward_hook", None)
    if type(encoder) is SchedulingEncoder:
        spec = encoder_metadata({"factory": "app.rl.encoders:SchedulingEncoder", "kwargs": {
            "max_meetings": encoder.max_meetings, "credit_scale": encoder.credit_scale}})
    elif type(encoder) is BasicEncoder:
        spec = {"factory": "app.rl.encoders:BasicEncoder", "kwargs": {}}
    else:
        spec = {"factory": _component_name(encoder), "kwargs": None, "requires_configuration": True}
    return {"schema_version": 1, "capacity": getattr(env.unwrapped, "capacity", None),
            "preference_weights": normalize_preference_weights(getattr(env.unwrapped, "preference_weights", None)),
            "encoder": spec, "reward_hook": None if reward_hook is None else {
                "factory": _component_name(reward_hook), "kwargs": None,
                "requires_configuration": True}}


def _save_inference_metadata(output: Path, env):
    encoder = getattr(env.unwrapped, "encoder", None)
    reward_hook = getattr(env.unwrapped, "reward_hook", None)
    capacity = getattr(env.unwrapped, "capacity", None)
    path = output / "inference.json"
    if path.exists():
        # The CLI supplies exact constructor kwargs before learning starts.
        # Do not overwrite these with guesses about custom component factories.
        supplied = json.loads(path.read_text(encoding="utf-8-sig"))
        if _with_default_weights(supplied)["preference_weights"] != _inference_metadata(env)["preference_weights"]:
            raise ValueError("Existing inference preference weights differ from the environment")
        if supplied.get("schema_version") != 1 or supplied.get("capacity") != capacity:
            raise ValueError("Existing inference metadata version/capacity differs from the environment")
        spec = supplied.get("encoder")
        if not isinstance(spec, dict) or not isinstance(spec.get("factory"), str):
            raise ValueError("Existing inference metadata must identify the encoder factory")
        if type(encoder) is BasicEncoder and spec != {"factory": "app.rl.encoders:BasicEncoder", "kwargs": {}}:
            raise ValueError("Existing inference encoder metadata differs from BasicEncoder")
        if type(encoder) is SchedulingEncoder:
            from app.rl_adapter import encoder_metadata
            if encoder_metadata(spec) != _inference_metadata(env)["encoder"]:
                raise ValueError("Existing inference encoder metadata differs from SchedulingEncoder")
        if (reward_hook is None) != (supplied.get("reward_hook") is None):
            raise ValueError("Existing inference reward metadata differs from the environment")
        if supplied.get("preference_weights") != _with_default_weights(supplied)["preference_weights"]:
            _write_json(path, _with_default_weights(supplied))
        return
    _write_json(path, _inference_metadata(env))


def train(training_env, validation_env, config: TrainingConfig, *,
          checkpoint: str | Path | None = None) -> TrainingResult:
    """Train toward a TOTAL step target; evaluation covers the entire given pool.

    Resume learns max(total_timesteps - checkpoint.num_timesteps, 0) steps.
    PPO rounds up to a full rollout: target 20,000 with n_steps=512 yields
    20,480 actual steps from zero. Checkpoints restore policy and optimizer,
    not exact in-progress rollout, episode, or random-generator state.
    """
    if training_env.unwrapped is validation_env.unwrapped:
        raise ValueError("Training and validation require separate environment instances")
    if training_env.observation_space != validation_env.observation_space or training_env.action_space != validation_env.action_space:
        raise ValueError("Training and validation spaces must match (including padded capacity)")
    if _environment_signature(training_env) != _environment_signature(validation_env):
        raise ValueError("Training and validation encoder/reward configurations must match")
    started = perf_counter()
    set_random_seed(config.seed, using_cuda=config.device.startswith("cuda"))
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint is None and (output / "baselines.json").exists():
        raise ValueError("Output directory already has a run; resume a checkpoint or use a new directory")
    training = Monitor(training_env, filename=str(output / "training.monitor.csv"),
                       override_existing=False)
    try:
        return _train_monitored(training_env, training, validation_env.unwrapped, config,
                                checkpoint, started, output)
    finally:
        # Flush/close files even on callback/model exceptions. The constructed
        # envs belong to the caller and remain usable with the returned model.
        for monitor in (training,):
            if monitor.results_writer is not None:
                monitor.results_writer.close()
                monitor.results_writer = None


def _train_monitored(training_env, training, validation, config, checkpoint, started, output):
    metadata = {
        "config": asdict(config), "checkpoint": str(checkpoint) if checkpoint else None,
        "versions": {name: version(name) for name in (
            "torch", "gymnasium", "stable-baselines3", "sb3-contrib", "numpy", "tensorboard")},
        "observation_space": str(training.observation_space),
        "action_space": str(training.action_space),
        "encoder": _component_name(getattr(training_env.unwrapped, "encoder", None)),
        "reward_hook": _component_name(getattr(training_env.unwrapped, "reward_hook", None)),
        "preference_weights": normalize_preference_weights(getattr(training_env.unwrapped, "preference_weights", None)),
        "limitations": ["Constraint/observation/reward semantics remain provisional.",
                        "Schedule completion is the environment outcome, not independent academic certification.",
                        "Every supplied evaluation request receives one rollout; no held-out subset.",
                        "Resume restores model/optimizer, not exact episode or random-generator state."],
    }
    _save_inference_metadata(output, training_env)
    supplied_metadata = json.loads((output / "inference.json").read_text(encoding="utf-8"))
    if checkpoint is None:
        model = initialize_model(training, config)
    else:
        # SB3 checks that requested architecture matches the stored policy.
        # Silently ignoring a newly configured network would mislabel the run.
        overrides = _model_kwargs(config)
        _policy_for(training, config)
        model = MaskablePPO.load(str(checkpoint), env=training, **overrides)
        _validate_checkpoint(model, checkpoint, training)
        previous_metadata = getattr(model, "_classpath_inference_metadata", {})
        if previous_metadata.get("data_fingerprint") != supplied_metadata.get("data_fingerprint"):
            raise ValueError("Resume data fingerprint differs from checkpoint metadata")
        model.set_random_seed(config.seed)
    model._classpath_env_signature = _environment_signature(training)
    model._classpath_inference_metadata = supplied_metadata
    metadata["effective_model"] = {
        "policy": type(model.policy).__name__, "policy_kwargs": model.policy_kwargs,
        "device": str(model.device),
    }
    if not (output / "config.json").exists():
        _write_json(output / "config.json", metadata)
    _append_jsonl(output / "config_history.jsonl", metadata)
    initial_steps = int(model.num_timesteps)
    remaining = max(config.total_timesteps - initial_steps, 0)
    compatibility = _evaluation_compatibility(validation, config, supplied_metadata)
    baselines = _baselines(output, checkpoint, compatibility)
    _restore_best(output, checkpoint, compatibility)
    session_id = uuid4().hex
    event = {"type": "resume" if checkpoint else "start", "session_id": session_id,
             "timestamp": datetime.now(timezone.utc).isoformat(),
             "checkpoint": str(checkpoint) if checkpoint else None,
             "initial_timesteps": initial_steps, "target_timesteps": config.total_timesteps,
             "remaining_timesteps": remaining,
             "history_byte_offsets": {str(path.relative_to(output)): path.stat().st_size
                                      for pattern in ("*.jsonl", "*.csv")
                                      for path in output.glob(pattern)}}
    _append_jsonl(output / "session_events.jsonl", event)
    episodes = EpisodeMetricsCallback(output, session_id=session_id)
    validation_callback = ValidationCallback(
        validation, output_dir=output, eval_freq=config.eval_freq,
        seed=config.seed, compatibility=compatibility, session_id=session_id, verbose=config.verbose,
    )
    validation_callback.model = model
    if baselines is None:
        # Only a genuinely fresh model is eligible for the untrained label.
        baselines = {"compatibility": compatibility,
                     "fixed": evaluate_all_requests(validation, seed=config.seed),
                     "untrained": evaluate_all_requests(validation, model, seed=config.seed)}
        _write_json(output / "baselines.json", baselines)
        _write_baseline_csv(output / "baselines.csv", baselines)
        validation_callback.consider({**baselines["untrained"], "timesteps": initial_steps},
                                     source="untrained")
    from .monitoring import RuntimeMonitorCallback
    runtime = RuntimeMonitorCallback(output, start_step=initial_steps)
    checkpoints = InferenceCheckpointCallback(output, config.checkpoint_freq)
    try:
        if remaining:
            model.learn(total_timesteps=remaining,
                        callback=[episodes, validation_callback, checkpoints, runtime],
                        reset_num_timesteps=checkpoint is None, tb_log_name="MaskablePPO")
        else:
            # SB3 does not install a logger until learn(); do not invoke learn(0).
            from stable_baselines3.common.logger import configure
            model.set_logger(configure(str(output / "tensorboard"), ["tensorboard"]))
            validation_callback.evaluate(final=True)
    except KeyboardInterrupt:
        path = _unused_path(output / f"interrupted_{model.num_timesteps}_steps.zip")
        _save_checkpoint(model, path)
        interrupted = {"checkpoint": str(path), "status": "interrupted", "session_id": session_id,
                       "last_safe_model_timesteps": int(model.num_timesteps),
                       "initial_timesteps": initial_steps, "target_timesteps": config.total_timesteps,
                       "remaining_timesteps": max(config.total_timesteps - model.num_timesteps, 0),
                       "resume": "Restores SB3 policy/optimizer; not exact rollout/episode/RNG state."}
        _write_json(path.with_suffix(".training.json"), interrupted)
        _append_jsonl(output / "training_runs.jsonl", interrupted)
        raise
    model_path = _unused_path(output / "final_model.zip")
    _save_checkpoint(model, model_path)
    count = len(episodes.episodes)
    completed = sum(e["completed"] for e in episodes.episodes)
    failed = sum(e["failed"] for e in episodes.episodes)
    metrics = {
        "session_id": session_id,
        "requested_timesteps": config.total_timesteps,
        "target_timesteps": config.total_timesteps, "remaining_timesteps": remaining,
        "expected_total_timesteps": initial_steps + math.ceil(remaining / config.n_steps) * config.n_steps,
        "rollout_roundup_timesteps": max(0, int(model.num_timesteps) - max(initial_steps, config.total_timesteps)),
        "initial_timesteps": initial_steps, "total_timesteps": model.num_timesteps,
        "added_timesteps": model.num_timesteps - initial_steps,
        "runtime_seconds": perf_counter() - started,
        "episodes": count, "completed": completed, "failed": failed,
        "completion_rate": completed / count if count else None,
        "failure_rate": failed / count if count else None,
        "mean_episode_reward": float(np.mean([e["reward"] for e in episodes.episodes])) if count else None,
        **_outcome_metrics(episodes.episodes),
        "episode_history": episodes.episodes, "validation_history": validation_callback.outcomes,
    }
    model.logger.record("time/runtime_seconds", metrics["runtime_seconds"])
    model.logger.dump(model.num_timesteps)
    _write_json(output / "metrics.json", metrics)
    _append_jsonl(output / "training_runs.jsonl", metrics)
    return TrainingResult(model=model, metrics=metrics, model_path=model_path)


def _evaluation_compatibility(env, config, inference):
    # CLI supplies a verified data fingerprint. Standalone callers also bind
    # actual request/catalog contents so equal spaces cannot silently reuse best.
    catalog_payload = {core.request.term: core.catalog for core in env._envs}
    fingerprint = hashlib.sha256(json.dumps(catalog_payload, sort_keys=True,
                                           allow_nan=False).encode()).hexdigest()
    return {"environment": _environment_signature(env), "inference": inference,
            "catalog_fingerprint": fingerprint,
            "requests": [request_identity(request) for request in env.requests],
            "request_ids": list(getattr(env, "request_ids", ())),
            "seed": config.seed, "max_steps": 256,
            "policy": config.policy, "net_arch": list(config.net_arch)}


def _checkpoint_root(checkpoint):
    path = Path(checkpoint).parent
    return path.parent if path.name in ("best", "checkpoints") else path


def _baselines(output, checkpoint, compatibility):
    path = output / "baselines.json"
    source = path if path.exists() else (_checkpoint_root(checkpoint) / path.name if checkpoint else path)
    if not source.exists():
        if checkpoint:
            raise ValueError("Resume requires prior baselines; refusing to label trained weights untrained")
        return None
    baselines = json.loads(source.read_text(encoding="utf-8"))
    if baselines.get("compatibility") != compatibility:
        raise ValueError("Existing baselines data/encoder/reward compatibility differs")
    if not path.exists():
        _write_json(path, baselines)
    csv_path = output / "baselines.csv"
    if not csv_path.exists():
        _write_baseline_csv(csv_path, baselines)
    return baselines


def _restore_best(output, checkpoint, compatibility):
    if checkpoint is None or (output / "best" / "best.json").exists():
        return
    source = _checkpoint_root(checkpoint) / "best"
    if not (source / "best.json").exists():
        raise ValueError("Resume requires existing best checkpoint results")
    previous = json.loads((source / "best.json").read_text(encoding="utf-8"))
    if previous.get("compatibility") != compatibility:
        raise ValueError("Prior best checkpoint data/encoder/reward compatibility differs")
    import shutil
    destination = output / "best"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("best.json", "best_model.zip", "best_model.metadata.json"):
        shutil.copyfile(source / name, destination / name)


def _write_baseline_csv(path, baselines):
    columns = ["baseline", "request_id", "request_index", "seed", "success", "failure",
               "dead_end", "step_cap", "steps", "terminal_return", "terminal_reward", "P"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for name in ("fixed", "untrained"):
            writer.writerows({"baseline": name, **row} for row in baselines[name]["results"])
