import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_package_paths_config_and_checkpoint():
    import app.planning as planning
    from app.rl_adapter import read_metadata
    from app.rl_data import CourseDataStore
    assert Path(planning.__file__).resolve().is_relative_to(ROOT / "app")
    config_path = ROOT / "configs" / "ppo_20000.json"
    config = json.loads(config_path.read_text())
    data = (config_path.parent / config["data_dir"]).resolve()
    assert data == ROOT / "data" / "scoped"
    for value in config["manifests"].values():
        assert (config_path.parent / value).resolve().is_file()
    output = (config_path.parent / config["training"]["output_dir"]).resolve()
    assert output.is_relative_to(ROOT / "runs")
    checkpoint = ROOT / "models" / "best_model.zip"
    assert read_metadata(checkpoint)["capacity"] == config["capacity"]
    summary = json.loads((ROOT / "results" / "rl_initial20000" / "summary.json").read_text())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == summary["checkpoint_sha256"]
    catalog = CourseDataStore(data).catalog("2026-fall")
    spec = importlib.util.spec_from_file_location("demo_policy", ROOT / "scripts" / "demo_policy.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    request = planning.PlanningInput.from_request(demo.builtin_request())
    assert request.min_credits == request.max_credits == 6
    assert all(cid in catalog for cid in request.required)
    from app.rl.environment import SchedulingEnv
    env = SchedulingEnv(catalog, request)
    env.reset(seed=7)
    assert any(env.action_mask()[:-1])
