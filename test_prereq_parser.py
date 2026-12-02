"""Tests for the LLM prerequisite converter. A fake LLM stands in for Qwen,
so these run without Ollama."""

import copy
import json

from app.llm.prereq_parser import canonical, clean_text, course_ids_in_text, parse_prereq
from csp_solver import CANT_TELL, check_prereq, eligibility, load_courses, solve
from scripts.parse_prereqs import is_structured, iter_courses


def fake_llm(answer):
    """An LLM that always replies with `answer` (a dict, or raw text)."""
    return lambda text: answer if isinstance(answer, str) else json.dumps(answer)


# --- the converter's safety checks ----------------------------------------

def test_accepts_good_answer_and_normalizes_ids():
    r = parse_prereq("(MATH 15000 with a C or better) or MATH 151.",
                     llm=fake_llm({"requirement": {"any": ["MATH 15000", "MATH 151"]},
                                   "conditions": ["C or better in MATH 15000"]}))
    assert r["status"] == "ok"
    assert r["tree"] == {"any": ["MATH 15000", "MATH 15100"]}
    assert r["conditions"] == ["C or better in MATH 15000"]


def test_rejects_invented_course():
    r = parse_prereq("STAT 31100.", llm=fake_llm({"requirement": {"all": ["STAT 31100", "MATH 25000"]}}))
    assert r["status"] == "rejected" and "MATH 25000" in r["reason"]


def test_rejects_bad_shapes_and_non_json():
    for bad in [{"requirement": {"either": ["STAT 31100"]}},     # unknown key
                {"requirement": {"any": []}},                     # empty group
                {"requirement": {"all": ["STAT 31100"], "any": ["STAT 31100"]}},  # two keys
                {"conditions": []},                               # no requirement
                "Sure! Here is the JSON you asked for"]:          # not JSON
        assert parse_prereq("STAT 31100.", llm=fake_llm(bad))["status"] == "rejected"


def test_clean_text_fixes_scraping_artifacts():
    raw = ("CSCI 12700 or equivalent, and; MATH 12400, or MATH 12500.; "
           "CSCI 12700 or equivalent, and; MATH 12400, or MATH 12500. Only open to Daedalus.")
    assert clean_text(raw) == ("CSCI 12700, and MATH 12400, or MATH 12500. "
                               "Only open to Daedalus.")
    # a meaningful "; or" is left alone
    assert clean_text("MATH 12550 with a B-; or MATH 12400") == "MATH 12550 with a B-; or MATH 12400"


def test_bare_number_belongs_to_previous_department():
    assert course_ids_in_text("CSCI 33500 and 34000 all with a C or better.") == {"CSCI 33500", "CSCI 34000"}


def test_safety_check_accepts_every_known_correct_answer():
    """If the LLM answered perfectly, nothing should be rejected."""
    for _, course in iter_courses():
        p = course.get("prerequisites")
        if is_structured(p) and p.get("text"):
            truth = {k: v for k, v in p.items() if k != "text"}
            r = parse_prereq(p["text"], llm=fake_llm({"requirement": truth}))
            assert r["status"] == "ok", (course["course_id"], r)
            assert canonical(r["tree"]) == canonical(p)


def test_canonical_ignores_order_and_nesting():
    a = {"all": ["A 10000", {"all": ["B 20000", "C 30000"]}]}
    b = {"all": ["C 30000", "B 20000", "A 10000"]}
    assert canonical(a) == canonical(b)
    assert canonical({"any": ["A 10000", {"other": "placement"}]}, drop_other=True) == "A 10000"


# --- yes / no / can't tell -------------------------------------------------

def test_three_answers():
    placement = {"any": ["MATH 12400", "MATH 12500", {"other": "placement exam"}]}
    assert check_prereq(placement, {"MATH 12500"}) is True         # has a course: yes
    assert check_prereq(placement, set()) is CANT_TELL             # might have the exam
    assert check_prereq({"all": ["STAT 21200", placement]}, set()) is False   # missing 212: no
    assert check_prereq({"all": ["STAT 21200", placement]}, {"STAT 21200"}) is CANT_TELL


# --- the solver using converted prerequisites ------------------------------

def stat213_with_llm():
    course = copy.deepcopy(load_courses("2026-fall")["STAT 21300"])
    course["llm_prerequisites"] = {
        "status": "ok", "conditions": [],
        "tree": {"any": ["MATH 12400", "MATH 12500", "MATH 12550",
                         {"other": "appropriate score on Hunter Math Placement Exam"}]}}
    return course


def test_eligibility_with_llm_tree():
    course = stat213_with_llm()
    assert eligibility(course, {"MATH 12500"})[0] == "ok_llm"
    status, msg = eligibility(course, set())
    assert status == "unknown" and "another way" in msg     # not blocked: placement exam


def test_llm_tree_can_block_and_solver_reports_it():
    courses = load_courses("2026-fall")
    courses["MATH 25000"] = copy.deepcopy(courses["MATH 25000"])     # text: "MATH 15500."
    courses["MATH 25000"]["llm_prerequisites"] = {"status": "ok", "tree": "MATH 15500", "conditions": []}
    results, report = solve(courses, required=["MATH 25000"], completed=[],
                            min_credits=0, max_credits=18)
    assert results == []
    assert "read by LLM" in report["blocked"]["MATH 25000"]


def test_real_checklist_wins_over_llm():
    course = copy.deepcopy(load_courses("2026-fall")["CSCI 23500"])     # has a real checklist
    course["llm_prerequisites"] = {"status": "ok", "tree": "MATH 10000", "conditions": []}
    assert eligibility(course, {"MATH 10000"})[0] == "blocked"


def test_without_parsed_file_behaviour_is_unchanged(tmp_path):
    for p in __import__("pathlib").Path("course_data").glob("*.json"):
        (tmp_path / p.name).write_text(p.read_text())
    courses = load_courses("2026-fall", data_dir=str(tmp_path))
    assert eligibility(courses["STAT 21300"], set())[1].startswith("text-only")


def test_parsed_file_is_loaded(tmp_path):
    for p in __import__("pathlib").Path("course_data").glob("*.json"):
        (tmp_path / p.name).write_text(p.read_text())
    (tmp_path / "parsed").mkdir()
    (tmp_path / "parsed" / "prereqs_llm.json").write_text(json.dumps(
        {"2026-fall": {"MATH 25000": {"status": "ok", "tree": "MATH 15500", "conditions": []},
                       "MATH 25400": {"status": "rejected", "reason": "x"}}}))
    courses = load_courses("2026-fall", data_dir=str(tmp_path))
    assert "llm_prerequisites" in courses["MATH 25000"]
    assert "llm_prerequisites" not in courses["MATH 25400"]     # rejected ones are ignored
