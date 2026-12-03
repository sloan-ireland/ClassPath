"""The evaluation's checker must catch broken schedules, because the RL
planner's output is graded by it. These feed it deliberately bad schedules."""

from app.scheduler import get_courses
from app.schemas import PlanningRequest
from scripts.eval_planners import SCENARIOS, check_schedule, csp_planner, evaluate, penalty

REQ = PlanningRequest.model_validate(SCENARIOS[0]["request"])  # Typical sophomore
COURSES = get_courses(REQ.term)


def good_schedule():
    return csp_planner(REQ, COURSES)["schedules"][0]


def test_csp_schedule_passes_and_scores_match():
    sched = good_schedule()
    assert check_schedule(sched, REQ, COURSES) == []
    assert penalty(sched, REQ, COURSES) == sched["score"]


def test_missing_required_course_is_caught():
    sched = good_schedule()
    sched["sections"] = [e for e in sched["sections"] if e["course"] != "CSCI 23500"]
    assert any("CSCI 23500 missing" in p for p in check_schedule(sched, REQ, COURSES))


def test_time_clash_is_caught():
    sched = good_schedule()
    math = next(e for e in sched["sections"] if e["course"] == "MATH 15500")
    sched["sections"].append(dict(math))   # same section twice = guaranteed overlap
    assert any("time clash" in p for p in check_schedule(sched, REQ, COURSES))


def test_made_up_section_is_caught():
    sched = good_schedule()
    sched["sections"][0]["section"] = "NOT-A-SECTION"
    assert check_schedule(sched, REQ, COURSES) == ["names a course or section that doesn't exist"]


def test_credit_range_is_caught():
    req = REQ.model_copy(update={"max_credits": 9})
    assert any("credits outside" in p for p in check_schedule(good_schedule(), req, COURSES))


def test_csp_gets_every_scenario_right():
    rows = evaluate()
    assert all(r["correct_outcome"] for r in rows), [r["scenario"] for r in rows
                                                     if not r["correct_outcome"]]
