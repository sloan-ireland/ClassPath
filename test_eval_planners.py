"""The evaluation's checker must catch broken schedules, because the RL
planner's output is graded by it. These feed it deliberately bad schedules."""

import json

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


# --- LLM-only baseline (fake model, so no Ollama needed) ---------------------

from scripts.eval_planners import ABLATION_PLANNERS, llm_only_planner, llm_prompt


def fake_llm(reply):
    return lambda system, user, think=False: reply


def test_llm_prompt_lists_every_requested_section():
    text = llm_prompt(REQ, COURSES)
    for cid in REQ.required + REQ.optional:
        for sec in COURSES[cid]["sections"]:
            assert f"section {sec['id']} " in text


def test_llm_schedule_is_graded_by_the_same_checker():
    good = good_schedule()
    reply = json.dumps({"schedules": [{"sections": [
        {"course": e["course"], "section": e["section"]} for e in good["sections"]]}]})
    out = llm_only_planner(REQ, COURSES, llm=fake_llm(reply))
    assert check_schedule(out["schedules"][0], REQ, COURSES) == []


def test_llm_clash_counts_as_invalid():
    good = good_schedule()
    entries = [{"course": e["course"], "section": e["section"]} for e in good["sections"]]
    reply = json.dumps({"schedules": [{"sections": entries + entries[:1]}]})
    out = llm_only_planner(REQ, COURSES, llm=fake_llm(reply))
    assert any("time clash" in p for p in check_schedule(out["schedules"][0], REQ, COURSES))


def test_unreadable_llm_output_is_no_schedule():
    out = llm_only_planner(REQ, COURSES, llm=fake_llm("Sure! Here is your schedule"))
    assert out["schedules"] == [] and "llm_error" in out["report"]


def test_every_ablation_variant_stays_correct():
    # Skip the two big first-year scenarios: without merging they take ~20s.
    quick = [sc for sc in SCENARIOS if "12550" not in str(sc["request"]["required"])]
    rows = evaluate(planners=ABLATION_PLANNERS, scenarios=quick)
    assert all(r["correct_outcome"] for r in rows), [(r["planner"], r["scenario"]) for r in rows
                                                     if not r["correct_outcome"]]


def test_llm_answer_with_words_around_json_is_read():
    good = good_schedule()
    entries = [{"course": e["course"], "section": e["section"]} for e in good["sections"]]
    reply = "<think></think>Here you go:\n```json\n" + json.dumps({"schedules": [{"sections": entries}]}) + "\n```"
    out = llm_only_planner(REQ, COURSES, llm=fake_llm(reply))
    assert check_schedule(out["schedules"][0], REQ, COURSES) == []


def test_looping_model_counts_as_failure():
    from scripts.eval_planners import ModelLooped

    def looping(system, user, think=False):
        raise ModelLooped("prediction aborted, token repeat limit reached")
    out = llm_only_planner(REQ, COURSES, llm=looping)
    assert out["schedules"] == [] and "ModelLooped" in out["report"]["llm_error"]


def test_llm_answer_followed_by_more_text_is_read():
    from scripts.eval_planners import extract_json
    assert extract_json('{"schedules": []}\nI hope this helps! {"note": 1}') == {"schedules": []}
    assert extract_json("{'schedules': []}") == {"schedules": []}


def test_unreadable_answer_on_should_fail_case_is_not_correct():
    from scripts.eval_planners import SCENARIOS as S
    fail_case = [sc for sc in S if sc["expect"] == "none"][:1]
    planner = {"LLM": lambda req, crs, top_k=3: llm_only_planner(req, crs, top_k,
                                                                llm=fake_llm("no idea"))}
    assert not evaluate(planners=planner, scenarios=fail_case)[0]["correct_outcome"]
