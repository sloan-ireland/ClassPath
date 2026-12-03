"""Tests for the logic checks in prereq_parser: answers that have the right
shape but read the sentence wrong. Each case is a real mistake Qwen made on
the Hunter catalog. A fake LLM stands in, so no Ollama is needed."""

import json

from app.llm.prereq_parser import clean_text, is_ambiguous, parse_prereq


def ask(text, requirement, conditions=()):
    answer = {"requirement": requirement, "conditions": list(conditions)}
    return parse_prereq(text, llm=lambda _t: json.dumps(answer))


# --- clean_text ----------------------------------------------------------------

def test_slash_between_courses_means_or():
    assert clean_text("MATH 10100/MATH 101EN with a C or better") == \
        "MATH 10100 or MATH 101EN with a C or better"


def test_any_number_of_repeats_collapses_to_one():
    rule = "MATH 12400 or MATH 12550, or placement exam."
    text = f"{rule}; {rule} Early College Initiative; {rule} Only open to Macaulay"
    assert clean_text(text) == f"{rule} Only open to Macaulay"


def test_double_or_typo():
    assert clean_text("MATH 12500 or or MATH 12550") == "MATH 12500 or MATH 12550"


def test_existing_clean_text_behaviour_kept():
    raw = ("CSCI 12700 or equivalent, and; MATH 12400, or MATH 12500.; "
           "CSCI 12700 or equivalent, and; MATH 12400, or MATH 12500. Only open to Daedalus.")
    assert clean_text(raw) == "CSCI 12700, and MATH 12400, or MATH 12500. Only open to Daedalus."
    assert clean_text("MATH 12550 with a B-; or MATH 12400") == "MATH 12550 with a B-; or MATH 12400"


# --- mistakes that must be rejected ---------------------------------------------

def test_or_read_as_and_is_rejected():            # MATH 12400 (via "/"), MATH 15200
    r = ask("MATH 12400 or MATH 12500 or MATH 12550 with a grade of C or better.",
            {"all": ["MATH 12400", "MATH 12500", "MATH 12550"]})
    assert r["status"] == "rejected" and "'or' read as AND" in r["reason"]


def test_and_read_as_or_is_rejected():            # CSCI 35700
    r = ask("CSCI 12700 and STAT 21300 or STAT 21400, and CSCI 22700 or CSCI 23500.",
            {"all": [{"any": ["CSCI 12700", "STAT 21300", "STAT 21400"]},
                     {"any": ["CSCI 22700", "CSCI 23500"]}]})
    assert r["status"] == "rejected" and "'and' read as OR" in r["reason"]


def test_dropped_course_is_rejected():            # STAT 21200 lost STAT 11300
    r = ask("MATH 12400 or MATH 12550, or STAT 11300 or appropriate score on placement exam.",
            {"any": ["MATH 12400", "MATH 12550", {"other": "placement exam"}]})
    assert r["status"] == "rejected" and "STAT 11300" in r["reason"]


def test_invented_path_is_rejected():             # MATH 15500 got "instructor permission"
    r = ask("(MATH 15000 with a C or better) or MATH 15100.",
            {"any": ["MATH 15000", "MATH 15100", {"other": "permission of the instructor"}]})
    assert r["status"] == "rejected" and "invented path" in r["reason"]


def test_course_hidden_in_other_is_rejected():    # MATH 10150
    r = ask("MATH 10100 or MATH 101EN with a grade of C or better.",
            {"any": ["MATH 10100", {"other": "MATH 101EN taken before"}]})
    assert r["status"] == "rejected"


def test_malformed_ids_are_rejected():            # MATH 37000 (catalog typo "MATH 2600")
    r = ask("Prereqs: MATH 15600, MATH 2600 and MATH 27500.",
            {"all": ["MATH 15600", "MATH 2600", "MATH 27500"]})
    assert r["status"] == "rejected" and "malformed" in r["reason"]


# --- things the checks must NOT reject ------------------------------------------

def test_restrictions_move_out_of_the_tree():     # MATH 10500, MATH 15500 (spring)
    r = ask("MATH 10400 with a C or better. Only open to Childhood Education majors.",
            {"all": ["MATH 10400", {"other": "Only open to Childhood Education majors"}]})
    assert r["status"] == "ok" and r["tree"] == "MATH 10400"
    assert "Only open to Childhood Education majors" in r["conditions"]


def test_correct_reading_with_grades_and_coreq_passes():
    r = ask("Prereq: MATH 12550 with a grade of B- or better; or MATH 12400 or MATH 12500 "
            "with a grade of C or better, AND coreq MATH 14000; or appropriate score on "
            "Hunter Math Placement Exam. Not open to students who have taken MATH 15000.",
            {"any": ["MATH 12550", "MATH 12400", "MATH 12500", {"other": "placement exam"}]})
    assert r["status"] == "ok", r


def test_parentheses_around_one_course_do_not_hide_the_or():
    r = ask("(MATH 15000 with a C or better) or MATH 15100.", {"all": ["MATH 15000", "MATH 15100"]})
    assert r["status"] == "rejected"
    assert ask("(MATH 15000 with a C or better) or MATH 15100.",
               {"any": ["MATH 15000", "MATH 15100"]})["status"] == "ok"


# --- uncertainty is decided by the code, not the model ----------------------------

def test_mixed_and_or_without_brackets_is_uncertain():
    assert is_ambiguous("STAT 21200 and STAT 21300 or STAT 21350.")
    assert not is_ambiguous("Prereq: CSCI 12700 and (MATH 15000 or MATH 16000).")
    assert not is_ambiguous("MATH 12400 or MATH 12500 with a C or better, AND coreq MATH 14000.")
    r = ask("STAT 21200 and STAT 21300 or STAT 21350.",
            {"all": ["STAT 21200", {"any": ["STAT 21300", "STAT 21350"]}]})
    assert r["status"] == "ok" and r["uncertain"] is True


# --- repairs: harmless slips the code fixes instead of rejecting ----------------

def test_bare_string_path_becomes_other():        # MATH 12600
    r = ask("MATH 12400 or MATH 12500 or appropriate score on placement exam.",
            {"any": ["MATH 12400", "MATH 12500", "appropriate score on placement exam"]})
    assert r["status"] == "ok"
    assert {"other": "appropriate score on placement exam"} in r["tree"]["any"]


def test_two_courses_in_one_string_are_split():   # MATH 31100
    r = ask("Prereqs: MATH 15600 and MATH 26000.", "MATH 15600 and MATH 26000")
    assert r["status"] == "ok" and r["tree"] == {"all": ["MATH 15600", "MATH 26000"]}


def test_same_course_twice_in_one_group_is_kept_once():   # MATH 15000, MATH 15200
    r = ask("MATH 12550 with a grade of B- or better; or MATH 12400 or MATH 12550 "
            "with a grade of C or better.", {"any": ["MATH 12550", "MATH 12400", "MATH 12550"]})
    assert r["status"] == "ok" and r["tree"] == {"any": ["MATH 12550", "MATH 12400"]}


def test_rejected_answer_gets_one_retry_with_the_reason():  # STAT 21200
    text = "MATH 12400 or MATH 12550, or STAT 11300."
    answers = iter([{"requirement": {"any": ["MATH 12400", "MATH 12550"]}},
                    {"requirement": {"any": ["MATH 12400", "MATH 12550", "STAT 11300"]}}])
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return json.dumps(next(answers))

    r = parse_prereq(text, llm=llm)
    assert r["status"] == "ok" and r["attempts"] == 2
    assert "STAT 11300" in prompts[1] and "rejected" in prompts[1]


def test_retries_stop_and_reject():
    r = parse_prereq("STAT 31100.", llm=lambda _p: json.dumps({"requirement": "MATH 25000"}))
    assert r["status"] == "rejected" and r["attempts"] == 2
