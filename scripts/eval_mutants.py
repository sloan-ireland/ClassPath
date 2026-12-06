"""Can the evaluation catch a broken solver? Plant one bug at a time and see.

If an evaluation would say 100% even for a buggy solver, the 100% means
nothing. Each "mutant" below is the real solver with one realistic bug
switched on while it runs. For each one we count how many of the checks
notice:

  - the hand-written scenarios (scripts/eval_planners.py)
  - the random brute-force requests (scripts/eval_bruteforce.py)

A mutant is "caught" if any request comes out wrong (wrong yes/no, a
schedule that breaks a rule, or a worse best schedule than brute force).

  python3 -m scripts.eval_mutants             # JSON data, 200 random requests
  python3 -m scripts.eval_mutants --save
"""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

import csp_solver
from scripts import eval_bruteforce, eval_planners

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

_real = {name: getattr(csp_solver, name) for name in
         ("blocks_overlap", "eligibility", "score_schedule", "build_domain")}


def overlap_back_to_back_clashes(a, b):
    # off-by-one: uses <= so 13:00-14:15 and 14:15-15:30 count as a clash
    return any(da == db and sa <= eb and sb <= ea for da, sa, ea in a for db, sb, eb in b)


def overlap_ignores_days(a, b):
    # forgets to compare days: Mon 10:00 and Tue 10:00 count as a clash
    return any(sa < eb and sb < ea for _, sa, ea in a for _, sb, eb in b)


def overlap_never(a, b):
    # clash check removed
    return False


def eligibility_ignores_prereqs(course, completed):
    return "ok", ""


def eligibility_any_as_all(course, completed):
    # treats "any" (OR) prereq lists as "all" (AND)
    prereq = course.get("prerequisites")
    if prereq and "any" in str(prereq):
        swapped = json.loads(json.dumps(prereq).replace('"any"', '"all"'))
        return _real["eligibility"]({**course, "prerequisites": swapped}, completed)
    return _real["eligibility"](course, completed)


def score_flipped(options, prefs):
    # keeps the WORST schedules instead of the best
    return -_real["score_schedule"](options, prefs)


def domain_first_section_only(cid, course, *args, **kwargs):
    # only ever tries the first time option of each course
    return _real["build_domain"](cid, course, *args, **kwargs)[:1]


MUTANTS = {
    "Back-to-back counts as a clash": {"blocks_overlap": overlap_back_to_back_clashes},
    "Clash check ignores the day": {"blocks_overlap": overlap_ignores_days},
    "No clash check": {"blocks_overlap": overlap_never},
    "Prereqs ignored": {"eligibility": eligibility_ignores_prereqs},
    "'any' prereqs read as 'all'": {"eligibility": eligibility_any_as_all},
    "Ranks worst schedules first": {"score_schedule": score_flipped},
    "Only tries one section per course": {"build_domain": domain_first_section_only},
}


@contextmanager
def mutant(patches):
    """Swap the bug into the solver only while solve() runs, so the grader
    (which never uses these functions for its checks) stays correct."""
    real_solve = csp_solver.solve

    def buggy_solve(*args, **kwargs):
        for name, fn in patches.items():
            setattr(csp_solver, name, fn)
        try:
            return real_solve(*args, **kwargs)
        finally:
            for name in patches:
                setattr(csp_solver, name, _real[name])

    csp_solver.solve = buggy_solve
    eval_planners.solve = buggy_solve
    eval_bruteforce.solve = buggy_solve
    try:
        yield
    finally:
        csp_solver.solve = eval_planners.solve = eval_bruteforce.solve = real_solve


def score_mutant(n, seed):
    rows = eval_planners.evaluate(planners={"CSP": eval_planners.csp_planner})
    scen_wrong = sum(not r["correct_outcome"] for r in rows)
    rand, _ = eval_bruteforce.run(n, seed, 200_000)
    rand_wrong = sum(not r["agree_exists"] or r["invalid_returned"] != []
                     or (r["truth_exists"] and not r["best_is_optimal"]) for r in rand)
    return scen_wrong, len(rows), rand_wrong, len(rand)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", choices=["supabase", "json"], default="json")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    os.environ["COURSE_SOURCE"] = args.source

    lines = ["| Solver | Hand-written scenarios wrong | Random requests wrong | Caught? |",
             "| --- | --- | --- | --- |"]
    sw, sn, rw, rn = score_mutant(args.n, args.seed)
    lines.append(f"| Real solver (no bug) | {sw}/{sn} | {rw}/{rn} | - |")
    for name, patches in MUTANTS.items():
        with mutant(patches):
            sw, sn, rw, rn = score_mutant(args.n, args.seed)
        caught = "yes" if sw or rw else "**no**"
        lines.append(f"| {name} | {sw}/{sn} | {rw}/{rn} | {caught} |")
        print(lines[-1], flush=True)
    md = (f"Course data: {args.source}; {args.n} random requests, seed {args.seed}\n\n"
          + "\n".join(lines))
    print("\n" + md)
    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "eval_mutants.md").write_text(md + "\n")
