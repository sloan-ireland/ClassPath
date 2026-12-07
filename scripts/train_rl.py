from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

# Set before optional numpy/torch imports, even when the caller has other defaults.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"

from app.planning import PlanningInput
from app.rl_data import CourseDataStore
from app.rl_requests import guard_learning_path, load_learning_splits, request_fingerprint

EXPECTED_COUNTS = {"train": 1000, "validation": 100}


def configure_cpu_threads():
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            raise RuntimeError("Start a fresh CLI process to enforce one Torch interop thread") from exc


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    config["_base_dir"] = str(path.parent)
    return config


def resolve(config, value):
    return (Path(config["_base_dir"]) / value).resolve()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _catalog_sources(data_dir, terms):
    """Validate all paths the store will open before handing it the catalog."""
    data_dir = guard_learning_path(data_dir)
    manifest_path = guard_learning_path(data_dir / "manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        specs = manifest.get("terms", {})
        if isinstance(specs, dict) and any("raw_tables" in row for row in specs.values()):
            paths = {manifest_path}
            for term in terms:
                spec = specs[term]
                for name in (*spec["raw_tables"].values(), spec["structured_prerequisites"]):
                    path = guard_learning_path(data_dir / name)
                    if not path.is_relative_to(data_dir):
                        raise ValueError("Catalog source path escapes data directory")
                    paths.add(path)
            return sorted(paths)
    return sorted(guard_learning_path(path) for path in data_dir.glob("*.json"))


def _check_preflight(path, fingerprints):
    previous = json.loads(path.read_text(encoding="utf-8-sig"))
    if previous.get("fingerprints") != fingerprints:
        raise ValueError(f"Preflight fingerprint mismatch; resume rejected: {path}")


def prepare(config, *, checkpoint=None):
    configure_cpu_threads()
    from app.rl.gym_env import measure_candidate_counts
    from app.rl.monitoring import estimate_training_memory
    from app.rl.rewards import normalize_preference_weights
    weights = normalize_preference_weights(config.get("preference_weights"))
    splits = load_learning_splits(config["manifests"], base_dir=config["_base_dir"])
    actual = {name: len(rows) for name, rows in splits.items()}
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Require FULL 1000 train / 100 validation; got {actual}; no automatic subset")
    data_dir = resolve(config, config["data_dir"]) if "data_dir" in config else ROOT / "data" / "scoped"
    terms = sorted({record.request.term for rows in splits.values() for record in rows})
    sources = _catalog_sources(data_dir, terms)
    store = CourseDataStore(data_dir)
    requests = {name: tuple(record.request for record in records) for name, records in splits.items()}
    catalogs = store.materialize(terms)
    counts = {name: measure_candidate_counts(catalogs, rows) for name, rows in requests.items()}
    maximum = max((n for rows in counts.values() for n in rows), default=0)
    capacity = config.get("capacity")
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < maximum:
        raise ValueError(f"Explicit integer capacity must cover all {maximum} combinations; no truncation")
    meta = inference_metadata(config)
    fingerprints = {"learning_sources": {name: {"path": str(resolve(config, config["manifests"][name])),
                    "sha256": _sha256(resolve(config, config["manifests"][name]))} for name in splits},
                    "catalog_sources": {str(path): _sha256(path) for path in sources},
                    "implementation_sources": {name: _sha256(ROOT / "app" / "rl" / name) for name in
                        ("environment.py", "gym_env.py", "encoders.py", "policies.py", "rewards.py", "rules.py")},
                    "capacity": capacity, "encoder": meta["encoder"],
                    "reward_hook": meta["reward_hook"], "preference_weights": weights,
                    "seed": config.get("training", {}).get("seed", 0)}
    fingerprint = hashlib.sha256(json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    output = resolve(config, config["training"]["output_dir"])
    saved_preflight = output / "preflight.json"
    if saved_preflight.exists():
        _check_preflight(saved_preflight, fingerprints)
    if checkpoint:
        checkpoint = Path(checkpoint)
        source_preflight = next((parent / "preflight.json" for parent in
            (checkpoint.parent, checkpoint.parent.parent) if (parent / "preflight.json").exists()), None)
        if source_preflight is None:
            raise ValueError("Resume checkpoint has no source preflight.json fingerprint metadata")
        _check_preflight(source_preflight, fingerprints)
    memory = estimate_training_memory(catalogs, requests, counts, capacity=capacity,
        encoder=meta["encoder"], training=config.get("training", {}), weights=weights)
    report = {"data_source": str(store.data_dir), "split_counts": actual,
              "preference_weights": weights,
              "candidate_counts": counts, "maximum_candidates": maximum, "capacity": capacity,
              "action_size": capacity + 1, "feasibility": "unconfirmed",
              "requests": {name: [{"id": record.identity, "fingerprint": request_fingerprint(record.request),
                                   "metadata": record.metadata}
                                   for record in rows] for name, rows in splits.items()},
              "benchmark_exclusion": "BENCHMARKS literals: required|optional Jaccard >= .8 or one edit excluded",
              "held_out_opened": False, "audit_opened": False,
              "fingerprints": fingerprints, "data_fingerprint": fingerprint,
              "memory": memory, "cpu_threads": 1,
              "status": "ready" if memory["sufficient"] else "insufficient_ram",
              "limitations": ["Unknown academic rules and meeting times remain explicit and blocked.",
                              "Component coverage does not verify registration links.",
                              "Unread held-out/witness files are not validated by this preflight."]}
    output.mkdir(parents=True, exist_ok=True)
    # First preflight remains the run's immutable provenance. Repeated dry runs
    # and resumes get a fresh transparent memory report without replacing it.
    target = output / "preflight_latest.json" if saved_preflight.exists() else saved_preflight
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not memory["sufficient"]:
        raise MemoryError(f"RAM preflight rejected full dataset: need {memory['estimated_additional_bytes']} "
                          f"additional bytes, available {memory['available_bytes']}; report: {target}. No subset selected.")
    return catalogs, requests, report


def inference_metadata(config):
    from app.rl_adapter import encoder_metadata
    from app.rl.rewards import normalize_preference_weights
    return {"schema_version": 1, "capacity": config["capacity"],
            "encoder": encoder_metadata(config.get("encoder")),
            "reward_hook": config.get("reward_hook"),
            "preference_weights": normalize_preference_weights(config.get("preference_weights"))}


def run_training(config, *, checkpoint=None):
    from app.rl_adapter import make_hook, read_metadata
    from app.rl.gym_env import SchedulingGymEnv
    checkpoint = checkpoint or config.get("checkpoint")
    if checkpoint:
        checkpoint = resolve(config, checkpoint)
        if not checkpoint.is_file():
            raise ValueError(f"Resume checkpoint does not exist: {checkpoint}")
    catalogs, requests, report = prepare(config, checkpoint=checkpoint)
    meta = {**inference_metadata(config), "data_fingerprint": report["data_fingerprint"]}
    if checkpoint:
        previous = read_metadata(checkpoint)
        if any(previous.get(key) != meta[key] for key in ("capacity", "encoder", "reward_hook", "preference_weights", "data_fingerprint")):
            raise ValueError("Resume data/encoder/reward settings differ from checkpoint metadata")
    from app.rl.training import TrainingConfig, train
    kwargs = dict(config.get("training", {}))
    if "output_dir" not in kwargs:
        raise ValueError("training.output_dir is required and relative to the config file")
    kwargs["output_dir"] = resolve(config, kwargs["output_dir"])
    training_config = TrainingConfig(**kwargs)
    output = Path(training_config.output_dir)
    existing_metadata = output / "inference.json"
    if existing_metadata.exists():
        previous = json.loads(existing_metadata.read_text(encoding="utf-8-sig"))
        from app.rl.rewards import normalize_preference_weights
        previous["preference_weights"] = normalize_preference_weights(previous.get("preference_weights"))
        if previous != meta:
            raise ValueError("Output directory contains different inference settings; choose a new output_dir")
    elif output.exists() and any(output.rglob("*.zip")):
        raise ValueError("Existing output checkpoints have no inference metadata; choose a new output_dir")
    output.mkdir(parents=True, exist_ok=True)
    # Write before learning, so best/periodic checkpoints can be recreated too.
    for name, payload in (("inference.json", meta), ("request_splits.json", report), ("cli_config.json", config)):
        path = output / name
        if not path.exists():
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    def env(rows):
        return SchedulingGymEnv(catalogs, rows, capacity=config["capacity"],
            encoder=make_hook(meta["encoder"]), reward_hook=make_hook(meta["reward_hook"]),
            preference_weights=meta["preference_weights"])
    training_env, validation_env = env(requests["train"]), env(requests["validation"])
    training_env.request_ids = tuple(row["id"] for row in report["requests"]["train"])
    validation_env.request_ids = tuple(row["id"] for row in report["requests"]["validation"])
    try:
        result = train(training_env, validation_env, training_config, checkpoint=checkpoint)
        # Explicit sidecars bind final and nested best/periodic checkpoints to
        # the same feature configuration. No checkpoints are silently rewritten.
        for saved in output.rglob("*.zip"):
            sidecar = saved.with_suffix(".metadata.json")
            if not sidecar.exists():
                sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return {"model_path": str(result.model_path), "metrics": result.metrics, "data": report}
    finally:
        training_env.close()
        validation_env.close()


def synthetic_smoke(output):
    """Tiny artificial software exercise; never uses a ClassPath training split."""
    from app.rl_adapter import PlannerConfig, plan_with_config
    from app.rl.gym_env import SchedulingGymEnv
    from app.rl.training import TrainingConfig, train
    term = "2026-fall"
    catalog = {"CSCI 99900": {"term": term, "course_id": "CSCI 99900", "credits": 3,
        "prerequisites": {"all": []}, "corequisites": None,
        "required_components": ["lecture"], "sections": [
            {"id": "synthetic", "type": "lecture", "schedule_type": "asynchronous", "meetings": []}]}}
    requests = [PlanningInput(term, required=("CSCI 99900",), min_credits=3, max_credits=3)]
    def env():
        return SchedulingGymEnv({term: catalog}, requests, capacity=2)
    training_env, validation_env = env(), env()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    meta = inference_metadata({"capacity": 2})
    (output / "inference.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    try:
        result = train(training_env, validation_env, TrainingConfig(total_timesteps=16,
            output_dir=output, n_steps=8, batch_size=4, n_epochs=1,
            eval_freq=8, n_eval_episodes=1, checkpoint_freq=8, seed=7))
        result.model_path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        # Load from disk through the same entry point the backend uses.
        planned = plan_with_config(requests[0], catalog, top_k=1,
            config=PlannerConfig(checkpoint=result.model_path, max_rollouts=2, max_steps=3))
        if len(planned["schedules"]) != 1:
            raise RuntimeError("Synthetic CPU save/load rollout did not complete")
        return {"scope": "synthetic software smoke only; no ClassPath policy training",
                "model_path": str(result.model_path), "metrics": result.metrics, "inference": planned}
    finally:
        training_env.close()
        validation_env.close()


def main(argv=None):
    configure_cpu_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train", action="store_true", help="Explicitly train after full-dataset RAM/fingerprint preflight")
    parser.add_argument("--checkpoint", help="Resume checkpoint: absolute path, or relative to config")
    parser.add_argument("--smoke", action="store_true", help="Only a 16-step synthetic CPU save/load test")
    parser.add_argument("--output", type=Path, help="Synthetic smoke output directory, relative to current directory")
    args = parser.parse_args(argv)
    if args.smoke:
        if args.config or args.train or args.checkpoint or not args.output:
            parser.error("--smoke requires --output and cannot use config/train/checkpoint")
        result = synthetic_smoke(args.output)
    else:
        if not args.config or args.output:
            parser.error("--config required; --output is only for smoke")
        config = read_config(args.config)
        if args.checkpoint and not args.train:
            parser.error("--checkpoint requires --train")
        result = run_training(config, checkpoint=args.checkpoint) if args.train else prepare(config)[2]
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
