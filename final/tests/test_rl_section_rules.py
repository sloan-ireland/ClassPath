from pathlib import Path

import pytest

from app.planning import PlanningInput
from app.rl.environment import SchedulingEnv
from app.rl_data import CourseDataStore


TERM = "2027-spring"
COURSE = "MATH 15500"


def section_env(fields, *, completed=(), allow_unknown=False, grades=None):
    section = {"id": "regular", "type": "LEC", "schedule_type": "asynchronous",
               "meetings": [], **fields}
    catalog = {COURSE: {"course_id": COURSE, "term": TERM, "credits": 4,
                       "required_components": ["LEC"], "sections": [section],
                       "prerequisites": {"all": []}, "corequisites": None}}
    return SchedulingEnv(catalog, PlanningInput(
        TERM, required=(COURSE,), completed=frozenset(completed),
        completed_grades=grades or {}, allow_unknown_rules=allow_unknown,
    ))


def reasons(env, index=0):
    return "; ".join(env.reset()[1]["masked_reasons"].get(index, ()))


@pytest.mark.parametrize("rule", [None, {"any": []}, {"all": [None]},
                                  {"text": "Instructor permission"}])
@pytest.mark.parametrize("allow_unknown", [False, True])
def test_unknown_section_prerequisites_follow_course_rule_policy(rule, allow_unknown):
    env = section_env({"prerequisites": rule}, allow_unknown=allow_unknown)
    assert env.action_mask()[0] is allow_unknown
    if allow_unknown:
        _, _, _, _, info = env.step(0)
        assert any("Unknown academic rule admitted: MATH 15500 section regular prerequisites:"
                   in warning for warning in info["warnings"])
    else:
        assert "MATH 15500 section regular prerequisites:" in reasons(env)


@pytest.mark.parametrize("allow_unknown", [False, True])
def test_known_section_failure_dominates_unknown_and_rejects_without_selection(allow_unknown):
    env = section_env({"prerequisites": {"all": ["MATH 15000", None]}},
                      allow_unknown=allow_unknown)
    assert not env.action_mask()[0]
    assert "missing MATH 15000" in reasons(env)
    observation, reward, terminated, truncated, info = env.step(0)
    assert observation["selections"] == ()
    assert reward == -1 and not terminated and not truncated
    assert info["invalid_action"]


@pytest.mark.parametrize("completed, legal", [
    ((), False), (("MATH 15000",), False),
    (("MATH 15000", "MATH 15100"), True), (("MATH 16000",), True),
])
def test_nested_section_course_tree(completed, legal):
    rule = {"any": [{"all": ["MATH 15000", "MATH 15100"]}, "MATH 16000"]}
    assert section_env({"prerequisites": rule}, completed=completed).action_mask()[0] is legal


@pytest.mark.parametrize("fields", [{}, {"prerequisites": {"all": []}},
                                  {"excluded_completed_courses": []}])
def test_optional_section_rules_and_explicit_empty_conditions(fields):
    assert section_env(fields).action_mask()[0]


@pytest.mark.parametrize("grade, allow_unknown, legal", [
    (None, False, False), (None, True, True), ("D", True, False), ("C", False, True),
])
def test_section_prerequisite_uses_completed_grades(grade, allow_unknown, legal):
    rule = {"all": ["MATH 15000"], "text": "MATH 15000 with a C or better"}
    env = section_env({"prerequisites": rule}, completed=("MATH 15000",),
                      grades={"MATH 15000": grade} if grade else {},
                      allow_unknown=allow_unknown)
    assert env.action_mask()[0] is legal
    if not legal:
        assert "grade" in reasons(env)


@pytest.mark.parametrize("excluded", [None, "MATH 12500", ("MATH 12500",),
                                      {}, [None], [123], ["bad"], ["MATH12500"]])
@pytest.mark.parametrize("allow_unknown", [False, True])
def test_malformed_section_exclusions_always_block(excluded, allow_unknown):
    env = section_env({"excluded_completed_courses": excluded}, allow_unknown=allow_unknown)
    assert not env.action_mask()[0]
    assert "section regular: malformed excluded_completed_courses" in reasons(env)


@pytest.mark.parametrize("allow_unknown", [False, True])
def test_section_exclusions_block_only_completed_intersection(allow_unknown):
    fields = {"excluded_completed_courses": ["MATH 12500", "MATH 12400"]}
    assert section_env(fields, completed=("MATH 15000",),
                       allow_unknown=allow_unknown).action_mask()[0]
    env = section_env(fields, completed=("MATH 12500",), allow_unknown=allow_unknown)
    assert not env.action_mask()[0]
    assert "excluded completed courses: MATH 12500" in reasons(env)


@pytest.mark.parametrize("field", ["corequisites", "pre_or_corequisites",
                                   "section_academic_rules", "restrictions"])
@pytest.mark.parametrize("allow_unknown", [False, True])
def test_other_section_academic_evidence_stays_unsupported(field, allow_unknown):
    env = section_env({"prerequisites": {"all": []}, field: {"all": []}},
                      allow_unknown=allow_unknown)
    assert not env.action_mask()[0]
    assert f"unsupported section academic evidence: {field}" in reasons(env)


def test_selected_courses_do_not_satisfy_section_prerequisites():
    env = section_env({"prerequisites": "MATH 15000"})
    catalog = env.catalog
    catalog["MATH 15000"] = {
        **catalog[COURSE], "course_id": "MATH 15000",
        "sections": [{"id": "prior", "type": "LEC", "schedule_type": "asynchronous", "meetings": []}],
    }
    env = SchedulingEnv(catalog, PlanningInput(TERM, required=("MATH 15000", COURSE)))
    prior = next(i for i, action in enumerate(env.actions) if action.course_id == "MATH 15000")
    target = next(i for i, action in enumerate(env.actions) if action.course_id == COURSE)
    env.step(prior)
    assert not env.action_mask()[target]
    assert "missing MATH 15000" in env._info()["masked_reasons"][target][0]


@pytest.fixture(scope="module")
def scoped_store():
    return CourseDataStore(Path(__file__).resolve().parents[1] / "data" / "scoped")


def scoped_env(store, course, term, completed):
    return SchedulingEnv(store.catalog(term), PlanningInput(
        term, required=(course,), completed=frozenset(completed),
    ))


@pytest.mark.parametrize("course, completed, expected", [
    ("MATH 15500", ("MATH 15000",), 6),
    ("MATH 15500", (), 0),
    ("MATH 15500", ("MATH 15100",), 6),
    ("STAT 21300", ("MATH 12500",), 18),
    ("STAT 21300", (), 0),
])
def test_real_scoped_spring_section_prerequisite_counts(scoped_store, course, completed, expected):
    env = scoped_env(scoped_store, course, TERM, completed)
    assert sum(env.action_mask()[:env.stop_action]) == expected
    if not expected:
        assert all(any("prerequisites:" in reason and "missing MATH" in reason
                       for reason in env._info()["masked_reasons"][i])
                   for i in range(env.stop_action))
    else:
        index = next(i for i in range(env.stop_action) if env.action_mask()[i])
        assert not env.step(index)[4]["invalid_action"]
        assert env.action_mask()[env.stop_action]
        assert env.step(env.stop_action)[4]["is_success"]


@pytest.mark.parametrize("completed", ["MATH 10100", "MATH 101EN", "MATH 10150"])
def test_real_scoped_fall_math12550_alternates_and_exclusion(scoped_store, completed):
    course, term = "MATH 12550", "2026-fall"
    env = scoped_env(scoped_store, course, term, (completed,))
    catalog = scoped_store.catalog(term)
    unsupported = {str(section["id"]) for section in catalog[course]["sections"]
                   if "section_academic_rules" in section}
    legal = [action for action, allowed in zip(env.actions[:env.stop_action], env.action_mask()) if allowed]
    assert legal
    assert all(not unsupported.intersection(action.section_ids) for action in legal)
    for i, action in enumerate(env.actions[:env.stop_action]):
        if unsupported.intersection(action.section_ids):
            assert not env.action_mask()[i]
            assert "unsupported section academic evidence: section_academic_rules" in reasons(env, i)

    excluded = scoped_env(scoped_store, course, term, (completed, "MATH 12500"))
    assert not any(excluded.action_mask()[:excluded.stop_action])
    for i in range(excluded.stop_action):
        assert "excluded completed courses: MATH 12500" in reasons(excluded, i)
