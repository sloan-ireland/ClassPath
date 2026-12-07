"""Check the CSP against brute force on random requests nobody hand-picked.

The 8-9 scenarios in eval_planners.py were written by the same person as the
solver, so 100% there doesn't prove much. Here we:

  1. generate random requests from the real course data (random courses,
     random completed courses, random credit ranges, a fixed seed so the
     run can be repeated),
  2. try EVERY combination of sections (brute force) and keep the ones the
     independent checker in eval_planners.py accepts,
  3. compare with the CSP:
       - does it agree on whether a schedule exists?
       - is its best schedule as good as the true best (same penalty)?
       - is every schedule it returns valid?

Brute force uses the same rule as the app for sections whose meeting time is
unknown: they can't be scheduled (dataset assumption). Requests where brute
force would need more than --max-combos combinations are skipped.

  python3 -m scripts.eval_bruteforce                # 200 requests, JSON data
  python3 -m scripts.eval_bruteforce -n 500 --seed 7 --save
"""

import argparse
import itertools
import json
import os
import random
import time
from math import prod
from pathlib import Path

from app.scheduler import get_courses
from app.schemas import PlanningRequest
from csp_solver import normalize_course_id, solve
from scripts.eval_planners import check_schedule, penalty, sections_clash

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TERMS = ["2026-fall", "2027-spring"]


def course_choices(course):
    """Every way to take a course: one section of each required component,
    with known meeting times, not clashing with itself."""
    per_component = [[s for s in course["sections"]
                      if s["type"] == comp and s["schedule_type"] != "unknown"]
                     for comp in course["required_components"]]
    return [combo for combo in itertools.product(*per_component)
            if not any(sections_clash(a, b) for a, b in itertools.combinations(combo, 2))]


def prereq_courses(course):
    """Course IDs named anywhere in a course's prereq checklist."""
    prereq = course.get("prerequisites") or {}
    tree = prereq if ("all" in prereq or "any" in prereq) else \
        (course.get("llm_prerequisites") or {}).get("tree")
    found = []

    def walk(node):
        if isinstance(node, str):
            found.append(normalize_course_id(node))
        elif isinstance(node, dict):
            for key in ("all", "any"):
                for item in node.get(key, []):
                    walk(item)
    walk(tree)
    return found


def random_request(rng, courses, term):
    usable = sorted(cid for cid, c in courses.items()
                    if c["credits"] and course_choices(c))
    picked = rng.sample(usable, rng.randint(2, 5))
    n_req = rng.randint(1, len(picked))
    required, optional = picked[:n_req], picked[n_req:]
    # Each prereq course is "completed" with probability 0.75, so some
    # requests are blocked by prereqs and most are not.
    completed = sorted({p for cid in picked for p in prereq_courses(courses[cid])
                        if rng.random() < 0.75})
    lo = rng.choice([0, 3, 6, 9, 12])
    hi = lo + rng.choice([3, 4, 6, 9])
    prefs = {}
    if rng.random() < 0.5:
        prefs["avoid_days"] = rng.sample(["Mon", "Tue", "Wed", "Thu", "Fri"], rng.randint(1, 2))
    if rng.random() < 0.5:
        prefs["earliest_start"] = rng.choice(["09:00", "10:00", "11:00"])
    return PlanningRequest.model_validate({
        "term": term, "required": required, "optional": optional,
        "completed": completed, "min_credits": lo, "max_credits": hi, "prefs": prefs})


def to_schedule(assignment):
    return {"sections": [{"course": cid, "section": s["id"]}
                         for cid, combo in assignment for s in combo]}


def brute_force(request, courses, max_combos):
    """All valid schedules' penalties, or None if there are too many to try."""
    options = []
    for cid in map(normalize_course_id, request.required):
        options.append([(cid, combo) for combo in course_choices(courses[cid])])
    for cid in map(normalize_course_id, request.optional):
        options.append([None] + [(cid, combo) for combo in course_choices(courses[cid])])
    if prod(len(o) for o in options) > max_combos:
        return None
    scores = []
    for pick in itertools.product(*options):
        sched = to_schedule([p for p in pick if p is not None])
        if not check_schedule(sched, request, courses):
            scores.append(penalty(sched, request, courses))
    return scores


def run(n, seed, max_combos):
    rng = random.Random(seed)
    data = {t: get_courses(t) for t in TERMS}
    rows, skipped = [], 0
    while len(rows) < n:
        term = rng.choice(TERMS)
        request = random_request(rng, data[term], term)
        courses = data[term]
        truth = brute_force(request, courses, max_combos)
        if truth is None:
            skipped += 1
            continue
        prefs = {k: v for k, v in request.prefs.model_dump().items() if v not in (None, [])}
        start = time.perf_counter()
        scheds, report = solve(courses, required=request.required, optional=request.optional,
                               completed=request.completed, min_credits=request.min_credits,
                               max_credits=request.max_credits, prefs=prefs, top_k=3)
        ms = (time.perf_counter() - start) * 1000
        invalid = [p for p in (check_schedule(s, request, courses) for s in scheds) if p]
        csp_best = min((penalty(s, request, courses) for s in scheds), default=None)
        true_best = min(truth, default=None)
        rows.append({
            "request": request.model_dump(),
            "truth_exists": bool(truth), "csp_exists": bool(scheds),
            "agree_exists": bool(truth) == bool(scheds),
            "true_best": true_best, "csp_best": csp_best,
            "best_is_optimal": csp_best == true_best,
            "invalid_returned": invalid, "valid_total": len(truth),
            "hit_node_limit": report["hit_node_limit"], "runtime_ms": round(ms, 2),
        })
    return rows, skipped


def summarize(rows, skipped, seed):
    feasible = [r for r in rows if r["truth_exists"]]
    lines = [
        f"Course data: {os.environ.get('COURSE_SOURCE', 'json')}", "",
        f"Random requests: {len(rows)} (seed {seed}; {skipped} skipped as too big to brute-force)",
        f"- with a valid schedule: {len(feasible)}, with none: {len(rows) - len(feasible)}",
        "",
        "| Check | Result |", "| --- | --- |",
        f"| Agrees with brute force on whether a schedule exists | "
        f"{sum(r['agree_exists'] for r in rows)}/{len(rows)} |",
        f"| Best schedule is the true best (when one exists) | "
        f"{sum(r['best_is_optimal'] for r in feasible)}/{len(feasible)} |",
        f"| Returned schedules that break a rule | "
        f"{sum(len(r['invalid_returned']) for r in rows)} |",
        f"| Hit the search limit | {sum(r['hit_node_limit'] for r in rows)} |",
    ]
    bad = [r for r in rows if not r["agree_exists"] or not r["best_is_optimal"]
           or r["invalid_returned"]]
    if bad:
        lines += ["", "Disagreements:"]
        for r in bad:
            q = r["request"]
            lines.append(f"- {q['term']} req={q['required']} opt={q['optional']} "
                         f"credits={q['min_credits']}-{q['max_credits']}: "
                         f"truth={r['true_best']} csp={r['csp_best']} "
                         f"invalid={r['invalid_returned']}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=200, help="number of random requests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-combos", type=int, default=200_000)
    ap.add_argument("--source", choices=["supabase", "json"], default="json")
    ap.add_argument("--save", action="store_true", help="write results/eval_bruteforce.{md,json}")
    args = ap.parse_args()
    os.environ["COURSE_SOURCE"] = args.source

    rows, skipped = run(args.n, args.seed, args.max_combos)
    md = summarize(rows, skipped, args.seed)
    print(md)
    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "eval_bruteforce.md").write_text(md + "\n")
        (RESULTS_DIR / "eval_bruteforce.json").write_text(json.dumps(rows, indent=2) + "\n")
