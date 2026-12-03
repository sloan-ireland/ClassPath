"""Compare schedule planners (CSP now, RL next) on the same student requests.

Every planner gets the SAME PlanningRequest and the SAME course data, and its
schedules are checked and scored HERE, by code that does not trust the planner:

  valid    no time clashes, credits in range, every required course present,
           no course with missing prereqs, one section of each required component
  penalty  the same heuristic for everyone (csp_solver.score_schedule), lower = better
  runtime  wall-clock time for the planner call

Run from the ClassPath folder (no Ollama or Supabase needed):

  python3 -m scripts.eval_planners            # table in the terminal (Supabase data)
  python3 -m scripts.eval_planners --save     # also writes results/eval_planners.{md,json}
  python3 -m scripts.eval_planners --source json   # offline, course_data/*.json

Adding the RL planner (Sloan): write a function with the same shape as
`csp_planner` below and add it to PLANNERS. It must return
{"schedules": [...], "report": {...}} where each schedule has
"sections": [{"course": "CSCI 23500", "section": "6008"}, ...].
Anything else in the output is ignored, so the RL planner can't grade itself.
"""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

from app import scheduler
from app.scheduler import get_courses
from app.schemas import PlanningRequest
from csp_solver import (DEFAULT_PREFS, Option, blocks_overlap, eligibility,
                        normalize_course_id, score_schedule, section_blocks, solve)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# A student who finished the intro sequence (used in several scenarios).
INTRO_DONE = ["CSCI 12700", "CSCI 13500", "CSCI 15000", "CSCI 16000", "MATH 15000"]

# expect: "schedule" = a valid schedule exists; "none" = the right answer is
# "no schedule" (e.g. a missing prereq), and the planner should say so.
SCENARIOS = [
    {"name": "Typical sophomore", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500", "CSCI 26000", "MATH 15500"],
                 "optional": ["CSCI 26500", "STAT 21300"],
                 "completed": INTRO_DONE, "min_credits": 12, "max_credits": 16}},
    {"name": "First-year, many sections", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["MATH 12550", "STAT 11300", "CSCI 12700"],
                 "optional": ["CSCI 15000"],
                 "completed": ["MATH 12500"], "min_credits": 9, "max_credits": 15}},
    {"name": "Same, no Mon/Fri, 11am-5pm", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["MATH 12550", "STAT 11300", "CSCI 12700"],
                 "optional": ["CSCI 15000"],
                 "completed": ["MATH 12500"], "min_credits": 9, "max_credits": 15,
                 "prefs": {"earliest_start": "11:00", "latest_end": "17:00",
                           "avoid_days": ["Mon", "Fri"]}}},
    {"name": "Lecture + recitation", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 13500", "CSCI 15000"],
                 "completed": ["CSCI 12700", "MATH 12500"],
                 "min_credits": 6, "max_credits": 12}},
    {"name": "Tight credit range", "expect": "schedule",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500"],
                 "optional": ["CSCI 26000", "CSCI 26500", "STAT 21300", "MATH 15500"],
                 "completed": INTRO_DONE, "min_credits": 9, "max_credits": 10}},
    {"name": "Spring 2027 sophomore", "expect": "schedule",
     "request": {"term": "2027-spring",
                 "required": ["CSCI 23500", "CSCI 26000"],
                 "optional": ["CSCI 26500", "MATH 15500", "STAT 21300"],
                 "completed": INTRO_DONE, "min_credits": 9, "max_credits": 15,
                 "prefs": {"avoid_days": ["Fri"]}}},
    {"name": "Missing prereq (should fail)", "expect": "none",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 33500"], "completed": [],
                 "min_credits": 0, "max_credits": 18}},
    {"name": "Two blocked courses (should fail)", "expect": "none",
     "request": {"term": "2026-fall",
                 "required": ["CSCI 23500", "CSCI 26000"],
                 "completed": ["CSCI 13500", "CSCI 15000"],
                 "min_credits": 0, "max_credits": 18}},
]


# ---------------------------------------------------------------------------
# Planners: each takes (request, courses, top_k) and returns
# {"schedules": [...], "report": {...}}

def csp_planner(request, courses, top_k=3):
    prefs = {k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}
    schedules, report = solve(courses, required=request.required,
                              optional=request.optional, completed=request.completed,
                              min_credits=request.min_credits,
                              max_credits=request.max_credits,
                              prefs=prefs, top_k=top_k)
    return {"schedules": schedules, "report": report}


PLANNERS = {
    "CSP": csp_planner,
    # "RL": rl_planner,   # Sloan: add here, same inputs and output shape
}


# ---------------------------------------------------------------------------
# Independent checks: rebuild every schedule from the course data

def lookup_sections(sched, courses):
    """{course_id: [section dicts]} from a schedule's (course, section) pairs.
    Raises KeyError if the planner named a course or section that doesn't exist."""
    picked = {}
    for entry in sched["sections"]:
        cid = normalize_course_id(entry["course"])
        sec = next(s for s in courses[cid]["sections"] if s["id"] == str(entry["section"]))
        picked.setdefault(cid, []).append(sec)
    return picked


def check_schedule(sched, request, courses):
    """Return a list of rule violations (empty = valid)."""
    try:
        picked = lookup_sections(sched, courses)
    except (KeyError, StopIteration):
        return ["names a course or section that doesn't exist"]

    problems = []
    completed = {normalize_course_id(c) for c in request.completed}
    allowed = {normalize_course_id(c) for c in request.required + request.optional}

    for cid in (normalize_course_id(r) for r in request.required):
        if cid not in picked:
            problems.append(f"required {cid} missing")
    for cid, secs in picked.items():
        if cid not in allowed:
            problems.append(f"{cid} was not requested")
        if sorted(s["type"] for s in secs) != sorted(courses[cid]["required_components"]):
            problems.append(f"{cid} needs one each of {courses[cid]['required_components']}")
        if eligibility(courses[cid], completed)[0] == "blocked":
            problems.append(f"{cid} prereqs not met")

    credits = sum(courses[cid]["credits"] for cid in picked)
    if not request.min_credits <= credits <= request.max_credits:
        problems.append(f"{credits} credits outside {request.min_credits}-{request.max_credits}")

    all_secs = [(cid, s) for cid, secs in picked.items() for s in secs]
    for (ca, a), (cb, b) in itertools.combinations(all_secs, 2):
        if blocks_overlap(section_blocks(a), section_blocks(b)):
            problems.append(f"time clash: {ca} sec {a['id']} vs {cb} sec {b['id']}")
    return problems


def penalty(sched, request, courses):
    """Score with the shared heuristic, recomputed here (not taken from the planner)."""
    prefs = {**DEFAULT_PREFS,
             **{k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}}
    completed = {normalize_course_id(c) for c in request.completed}
    options = []
    for cid, secs in lookup_sections(sched, courses).items():
        blocks = [b for s in secs for b in section_blocks(s)]
        warnings = [s["id"] for s in secs if s["schedule_type"] == "unknown"]
        if eligibility(courses[cid], completed)[0] in ("unknown", "ok_llm"):
            warnings.append(cid)
        options.append(Option(cid, tuple(secs), blocks, courses[cid]["credits"], warnings))
    return score_schedule(options, prefs)


# ---------------------------------------------------------------------------
# Run everything

def evaluate(planners=PLANNERS, scenarios=SCENARIOS, top_k=3):
    rows = []
    for sc in scenarios:
        request = PlanningRequest.model_validate(sc["request"])
        courses = get_courses(request.term)
        for name, plan in planners.items():
            start = time.perf_counter()
            out = plan(request, courses, top_k=top_k)
            ms = (time.perf_counter() - start) * 1000

            scheds = out.get("schedules", [])
            problems = [check_schedule(s, request, courses) for s in scheds]
            n_valid = sum(not p for p in problems)
            scores = [penalty(s, request, courses) for s, p in zip(scheds, problems) if not p]
            found = "schedule" if scheds else "none"
            rows.append({
                "scenario": sc["name"], "planner": name,
                "expected": sc["expect"], "got": found,
                "correct_outcome": found == sc["expect"] and n_valid == len(scheds),
                "schedules": len(scheds), "valid": n_valid,
                "best_penalty": min(scores) if scores else None,
                "runtime_ms": round(ms, 1),
                "nodes": out.get("report", {}).get("nodes_explored"),
                "problems": [p for p in problems if p],
                "blocked": out.get("report", {}).get("blocked", {}),
            })
    return rows


def summarize(rows):
    summary = {}
    for name in dict.fromkeys(r["planner"] for r in rows):
        mine = [r for r in rows if r["planner"] == name]
        total = sum(r["schedules"] for r in mine)
        solved = [r for r in mine if r["best_penalty"] is not None]
        summary[name] = {
            "correct_outcomes": f"{sum(r['correct_outcome'] for r in mine)}/{len(mine)}",
            "valid_schedules": f"{sum(r['valid'] for r in mine)}/{total}",
            "avg_best_penalty": round(sum(r["best_penalty"] for r in solved) / len(solved), 2)
                                if solved else None,
            "avg_runtime_ms": round(sum(r["runtime_ms"] for r in mine) / len(mine), 1),
        }
    return summary


def to_markdown(rows, summary):
    def cell(v):
        return "-" if v is None else str(v)
    lines = ["| Scenario | Planner | Expected | Got | Valid | Best penalty | Runtime (ms) | Nodes |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        mark = "" if r["correct_outcome"] else " ✗"
        lines.append(f"| {r['scenario']} | {r['planner']} | {r['expected']} | {r['got']}{mark} "
                     f"| {r['valid']}/{r['schedules']} | {cell(r['best_penalty'])} "
                     f"| {r['runtime_ms']} | {cell(r['nodes'])} |")
    lines += ["", "| Planner | Correct outcomes | Valid schedules | Avg best penalty | Avg runtime (ms) |",
              "| --- | --- | --- | --- | --- |"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['correct_outcomes']} | {s['valid_schedules']} "
                     f"| {cell(s['avg_best_penalty'])} | {s['avg_runtime_ms']} |")
    problems = [(r["scenario"], r["planner"], p) for r in rows for p in r["problems"]]
    if problems:
        lines += ["", "Invalid schedules:"]
        lines += [f"- {sc} / {pl}: {'; '.join(p)}" for sc, pl, p in problems]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true", help="write results/eval_planners.{md,json}")
    ap.add_argument("--source", choices=["supabase", "json"], default="supabase",
                    help="course data to evaluate on (default: supabase, like the app)")
    args = ap.parse_args()
    os.environ["COURSE_SOURCE"] = args.source

    rows = evaluate()
    summary = summarize(rows)
    used = sorted(set(scheduler.data_source.values()))
    md = f"Course data: {', '.join(used)}\n\n" + to_markdown(rows, summary)
    print(md)
    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "eval_planners.md").write_text(md + "\n")
        (RESULTS_DIR / "eval_planners.json").write_text(
            json.dumps({"data_source": used, "summary": summary, "rows": rows}, indent=2) + "\n")
        print(f"\nSaved to {RESULTS_DIR}/eval_planners.md and .json")
