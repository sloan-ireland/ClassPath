"""The brute-force check must agree with the CSP, and must catch a solver
that is valid but not optimal (the hand-written scenarios can't)."""

from scripts import eval_bruteforce
from scripts.eval_mutants import MUTANTS, mutant
from scripts.eval_planners import sections_clash


def sec(days, start, end):
    return {"meetings": [{"days": days, "start": start, "end": end}]}


def test_grader_clash_rules():
    a = sec(["Mon", "Wed"], "10:00", "11:15")
    assert sections_clash(a, sec(["Wed"], "11:00", "12:00"))      # overlaps on Wed
    assert not sections_clash(a, sec(["Mon"], "11:15", "12:30"))  # back-to-back is fine
    assert not sections_clash(a, sec(["Tue"], "10:00", "11:15"))  # different day
    assert not sections_clash(a, sec([], None, None))             # online, no time


def test_csp_matches_brute_force_on_random_requests():
    rows, _ = eval_bruteforce.run(40, seed=1, max_combos=50_000)
    assert all(r["agree_exists"] and not r["invalid_returned"] for r in rows)
    assert all(r["best_is_optimal"] for r in rows if r["truth_exists"])


def test_brute_force_catches_a_solver_that_ranks_badly():
    with mutant(MUTANTS["Ranks worst schedules first"]):
        rows, _ = eval_bruteforce.run(40, seed=1, max_combos=50_000)
    assert any(r["truth_exists"] and not r["best_is_optimal"] for r in rows)
