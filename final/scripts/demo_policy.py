from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ[_name] = "1"


def builtin_request(term="2026-fall"):
    """New seven-field demo input, not a training record or schedule answer."""
    return dict(term=term, required=["CSCI 23500", "CSCI 26000"], optional=[],
                completed=["CSCI 12700", "CSCI 13500", "CSCI 15000", "CSCI 16000", "MATH 15000"],
                min_credits=6, max_credits=6,
                prefs={"earliest_start": "10:00", "avoid_days": ["Fri"]})


def read_request(path, term):
    from app.planning import PlanningInput
    raw = builtin_request(term) if path is None else json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Input must be a Carlos seven-field request JSON object")
    allowed = {"term", "required", "optional", "completed", "min_credits", "max_credits", "prefs"}
    if set(raw) - allowed:
        raise ValueError(f"Unexpected request fields: {sorted(set(raw) - allowed)}")
    raw.setdefault("term", term)
    for key in ("required", "optional", "completed"):
        if key in raw and (not isinstance(raw[key], list) or
                           any(not isinstance(cid, str) for cid in raw[key])):
            raise ValueError(f"{key} must be a list of course IDs")
    for key in ("min_credits", "max_credits"):
        if key in raw and (isinstance(raw[key], bool) or not isinstance(raw[key], (float, int))):
            raise ValueError(f"{key} must be numeric")
    if not isinstance(raw.get("prefs", {}), dict):
        raise ValueError("prefs must be an object")
    return PlanningInput.from_request(raw), raw


def compact_report(report):
    """Retain outcomes and actual failure reasons without thousands of padding slots."""
    result = {key: value for key, value in report.items() if key != "outcomes"}
    result["outcomes"] = []
    for outcome in report.get("outcomes", []):
        reasons = Counter(reason for group in (outcome.get("masked_reasons") or {}).values()
                          for reason in group if reason != "padded candidate slot")
        result["outcomes"].append({
            **{k: v for k, v in outcome.items() if k != "masked_reasons"},
            "failure_reasons": dict(reasons.most_common(12)),
        })
    return result


def describe_schedule(schedule, catalog):
    """Resolve selected IDs against the same runtime catalog used by the adapter."""
    courses = []
    for selection in schedule["selections"]:
        cid = selection["course_id"]
        record = catalog[cid]
        sections = {str(row["id"]): row for row in record["sections"]}
        courses.append(dict(course_id=cid, title=record.get("title"), credits=record.get("credits"),
                            sections=[dict(section_id=sid, component=sections[sid].get("type"),
                                           schedule_type=sections[sid].get("schedule_type"),
                                           meetings=sections[sid].get("meetings", []))
                                      for sid in selection["section_ids"]]))
    credits = [row["credits"] for row in courses]
    return {**schedule, "courses": courses,
            "total_credits": sum(credits) if all(c is not None for c in credits) else None,
            "episode_reward": schedule.get("score")}


def run(request, checkpoint, top_k, *, source="local", env_file=None):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    from app.rl_adapter import PlannerConfig, plan_with_config
    from app.rl_data import CourseDataStore
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint not found: {checkpoint}")
    started = perf_counter()
    if source == "supabase":
        from app.supabase_catalog import ClassPathCatalogReader, ClassPathConfig
        reader = ClassPathCatalogReader(ClassPathConfig.from_env(env_file), data_dir=ROOT / "data" / "scoped")
        catalog, data_report = reader.load_catalog(request.term, request.required + request.optional)
    else:
        catalog = CourseDataStore(ROOT / "data" / "scoped").catalog(request.term)
        data_report = {"data_source": "local"}
    retrieval_seconds = perf_counter() - started
    started = perf_counter()
    result = plan_with_config(request, catalog, top_k=top_k,
        config=PlannerConfig(checkpoint=checkpoint, max_rollouts=12, max_steps=256,
                             seed=7, deterministic=False))
    result["report"] = compact_report(result["report"])
    result["report"]["data"] = data_report
    result["report"]["timing"] = {"retrieval_seconds": retrieval_seconds,
                                "rl_seconds": perf_counter() - started}
    result["schedules"] = [describe_schedule(row, catalog) for row in result["schedules"]]
    result.update(status="ok" if result["schedules"] else "no_schedule", term=request.term,
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  cpu_threads=1, seed=7,
                  caveat="Provisional academic validity; component coverage does not verify registration links. "
                         "Registration pairing is unconfirmed; unknown academic rules/times remain explicit.")
    return result


def display(result):
    print(f"ClassPath saved-policy inference | {result.get('term', 'unknown term')} | CPU threads: 1")
    print(f"Status: {result['status']}")
    if result["status"] == "error":
        print(result["error"])
        return
    print(f"Checkpoint: {result['checkpoint']}")
    print(f"Course data: {result['report']['data']['data_source']}")
    timing = result["report"]["timing"]
    print(f"Retrieval: {timing['retrieval_seconds']:.3f}s | RL including model load: {timing['rl_seconds']:.3f}s")
    changed = result["report"]["data"].get("changed_rules", [])
    if changed:
        print(f"Changed academic rules require review: {changed}")
    for number, schedule in enumerate(result["schedules"], 1):
        print(f"\nSchedule {number}: {schedule['total_credits']:g} credits | episode reward {schedule['episode_reward']:+.6f}")
        for course in schedule["courses"]:
            print(f"  {course['course_id']} | {course['credits']:g} credits | {course['title']}")
            for section in course["sections"]:
                meetings = "; ".join(f"{'/'.join(m.get('days') or ['unknown days'])} "
                                     f"{m.get('start') or 'unknown'}-{m.get('end') or 'unknown'}"
                                     for m in section["meetings"])
                if not meetings:
                    meetings = "asynchronous" if section["schedule_type"] == "asynchronous" else "unknown meeting times"
                print(f"    {section['section_id']} ({section['component']}): {meetings}")
        for warning in schedule.get("warnings", []):
            print(f"  Warning: {warning}")
    report = result["report"]
    print("\nRollouts={rollouts}, failures={failures}, step_limits={step_limits}, "
          "rejected={rejected}, duplicates={duplicates}".format(**report))
    if not result["schedules"]:
        print("No schedule found within 12 saved-policy rollouts; this does not prove infeasibility.")
        shown = set()
        for outcome in report.get("outcomes", []):
            details = {k: outcome.get(k) for k in ("missing_required", "minimum_credit_shortfall",
                       "unavailable_courses", "warnings", "failure_reasons") if outcome.get(k)}
            text = json.dumps(details, sort_keys=True)
            if details and text not in shown:
                print(f"  Failure details: {text}")
                shown.add(text)
    print(result["caveat"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Carlos seven-field request JSON; default is a new built-in request")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "best_model.zip")
    parser.add_argument("--term", default="2026-fall", help="Default term when input omits it")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--source", choices=("local", "supabase"), default="local")
    parser.add_argument("--env-file", type=Path, help="Local file containing CLASSPATH_SUPABASE_* settings")
    parser.add_argument("--output-json", "--output", type=Path, help="Also write JSON to a NEW file; existing files are preserved")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        if args.output_json and args.output_json.exists():
            raise ValueError(f"Output already exists; choose a new path: {args.output_json}")
        request, raw = read_request(args.input, args.term)
        result = run(request, args.checkpoint.resolve(), args.top_k, source=args.source, env_file=args.env_file)
        result["request"] = raw
        exit_code = 0 if result["schedules"] else 1
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, KeyError) as exc:
        result = dict(status="error", error=f"{type(exc).__name__}: {exc}", term=args.term)
        exit_code = 2
    display(result)
    if args.output_json and not args.output_json.exists():
        try:
            with args.output_json.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except (OSError, ValueError) as exc:
            print(f"Could not write JSON: {exc}", file=sys.stderr)
            return 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
