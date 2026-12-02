"""Turn plain-text prerequisites into a checklist the CSP solver can check.

Example:
  "(MATH 15000 with a C or better) or MATH 15100."
    -> {"any": ["MATH 15000", "MATH 15100"]}
       conditions: ["C or better in MATH 15000"]

The checklist ("tree") uses the same shape as course_data/*.json:
  "CSCI 12700"            a course the student must have taken
  {"all": [...]}          every item is needed (AND)
  {"any": [...]}          at least one item is needed (OR)
  {"other": "..."}        a path that is NOT a course (placement exam,
                          instructor permission...). The solver can't check
                          these, so they count as "can't tell".

Safety rule: the LLM is never trusted blindly. Every answer goes through
validate(); if it fails, the course stays "unverified" (text only).
"""

import json
import os
import re

import requests

from csp_solver import normalize_course_id

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3:4b")

SYSTEM_PROMPT = """
You convert university prerequisite sentences into a JSON checklist.

Return ONLY a JSON object:
{
  "requirement": <tree>,
  "conditions": [<strings>],
  "uncertain": <true or false>
}

A <tree> is one of:
  "DEPT 12345"                       a single course
  {"all": [<tree>, <tree>, ...]}      every item required (AND)
  {"any": [<tree>, <tree>, ...]}      at least one item required (OR)
  {"other": "<short description>"}    a requirement that is NOT a course
                                      (placement exam, permission, test score)

Rules:
- Use ONLY course IDs that appear in the sentence. Never add courses.
- Write course IDs as DEPT + 5 digits, e.g. "MATH 155" -> "MATH 15500".
- Grade requirements ("with a C or better") go in "conditions", not the tree.
- "or equivalent" adds nothing; ignore it.
- "A and B or C" means A and (B or C), the way an advisor reads it.
- If the sentence repeats itself (separated by ";"), read it once.
- If you are unsure how to group and/or, still answer but set "uncertain": true.
- If there is no course requirement at all, use {"other": "..."}.
- Corequisites ("coreq", "corequisite", "concurrently") are NOT prerequisites.
  Leave them out of the tree and add them to "conditions",
  e.g. "corequisite: MATH 14000".

Examples:
Sentence: "STAT 31100."
{"requirement": "STAT 31100", "conditions": [], "uncertain": false}

Sentence: "(MATH 15000 with a C or better) or MATH 15100."
{"requirement": {"any": ["MATH 15000", "MATH 15100"]},
 "conditions": ["C or better in MATH 15000"], "uncertain": false}

Sentence: "CSCI 13500 and CSCI 15000, or permission of the instructor."
{"requirement": {"any": [{"all": ["CSCI 13500", "CSCI 15000"]},
                         {"other": "permission of the instructor"}]},
 "conditions": [], "uncertain": false}
"""

# "CSCI 33500", "Math 155", "CSCI-26000" ... or a bare 5-digit number like the
# "34000" in "CSCI 33500 and 34000", which belongs to the department before it.
COURSE_ID_RE = re.compile(r"\b(?:([A-Za-z]{2,5})[\s-]?(\d{3,5}[A-Za-z]*)|(\d{5}))\b")
NOT_DEPTS = {"AND", "OR", "WITH", "OF", "THE", "TEST", "LEVEL", "SCORE"}


def course_ids_in_text(text):
    """Every course ID mentioned in the sentence, normalized ('MATH 155' -> 'MATH 15500')."""
    ids, last_dept = set(), None
    for dept, num, bare in COURSE_ID_RE.findall(text):
        if dept and dept.upper() in NOT_DEPTS:   # "and 34000" -> just a bare number
            dept, bare = "", num if len(num) == 5 and num.isdigit() else ""
        if dept:
            last_dept = dept.upper()
            ids.add(normalize_course_id(f"{dept} {num}"))
        elif bare and last_dept:
            ids.add(normalize_course_id(f"{last_dept} {bare}"))
    return ids


def clean_text(text):
    """Fix scraping artifacts before the LLM sees the sentence.
    - The catalog often repeats the rule: "A and B.; A and B. Only open to ..."
      -> keep one copy.
    - "CSCI 12700 or equivalent, and; MATH ..." -> the ";" after "and" made the
      model split the rule in the wrong place, so drop it.
    - "or equivalent" can't be checked and the model kept turning it into a
      fake course ("OR EQUIVALENT"), so remove it.
    """
    first, sep, rest = text.partition(".; ")
    if sep and rest.startswith(first):
        text = rest
    text = re.sub(r"\s*\bor (?:its )?equivalent\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\band;\s*", "and ", text).strip()


def call_ollama(text):
    """Ask the local Qwen model to convert one sentence. Returns raw text."""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Sentence: {text!r}"},
            ],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


class InvalidTree(ValueError):
    pass


def validate(tree, allowed_ids):
    """Check the tree's shape and that it only uses courses from the sentence.
    Returns a cleaned copy (IDs normalized) or raises InvalidTree."""
    if isinstance(tree, str):
        cid = normalize_course_id(tree)
        if cid not in allowed_ids:
            raise InvalidTree(f"invented course {cid!r} (not in the sentence)")
        return cid
    if not isinstance(tree, dict) or len(tree) != 1:
        raise InvalidTree(f"bad node: {tree!r}")
    (key, value), = tree.items()
    if key == "other":
        if not isinstance(value, str) or not value.strip():
            raise InvalidTree("'other' needs a description")
        return {"other": value.strip()}
    if key in ("all", "any"):
        if not isinstance(value, list) or not value:
            raise InvalidTree(f"'{key}' needs a non-empty list")
        return {key: [validate(item, allowed_ids) for item in value]}
    raise InvalidTree(f"unknown key {key!r}")


def parse_prereq(text, llm=call_ollama):
    """Convert one sentence. Always returns a dict:
       {"status": "ok", "tree": ..., "conditions": [...], "uncertain": bool}
    or {"status": "rejected", "reason": "...", "raw": "..."}.
    `llm` can be swapped for a fake in tests."""
    text = clean_text(text)
    raw = llm(text)
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return {"status": "rejected", "reason": "LLM did not return JSON", "raw": raw}
    if not isinstance(answer, dict) or "requirement" not in answer:
        return {"status": "rejected", "reason": "missing 'requirement'", "raw": raw}
    try:
        tree = validate(answer["requirement"], course_ids_in_text(text))
    except InvalidTree as error:
        return {"status": "rejected", "reason": str(error), "raw": raw}
    conditions = [c for c in answer.get("conditions", []) if isinstance(c, str)]
    return {"status": "ok", "tree": tree, "conditions": conditions,
            "uncertain": bool(answer.get("uncertain", False))}


# ---------------------------------------------------------------------------
# Comparing two trees (used to measure accuracy against known answers)

def canonical(tree, drop_other=False):
    """A form where equal rules compare equal: order doesn't matter,
    nested same-type groups are merged, one-item groups are unwrapped."""
    if isinstance(tree, str):
        return normalize_course_id(tree)
    (key, value), = ((k, v) for k, v in tree.items() if k != "text")
    if key == "other":
        return None if drop_other else ("other",)
    parts = set()
    for item in value:
        c = canonical(item, drop_other)
        if c is None:
            continue
        if isinstance(c, tuple) and c[0] == key:   # {"all":[{"all":[A,B]},C]} == all[A,B,C]
            parts |= c[1]
        else:
            parts.add(c)
    if not parts:
        return None
    if len(parts) == 1:
        return next(iter(parts))
    return (key, frozenset(parts))
