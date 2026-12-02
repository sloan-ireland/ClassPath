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
validate() (right shape, no invented courses) and logic_problems() (no dropped
courses, "or" not read as AND, no invented paths...). If either fails, the
course stays "unverified" (text only).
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
- Enrollment restrictions are NOT prerequisites: "Only open to ...",
  "Not open to students who have taken ...", "Not credited ...",
  "Early College Initiative", honors programs, majors. Put them in
  "conditions", never in the tree.
- A list joined by "or" stays an "any" group even when a grade follows it:
  "MATH 12400, MATH 12500, or MATH 12550 with a C or better" is
  {"any": ["MATH 12400", "MATH 12500", "MATH 12550"]}.
- Every course in the sentence's requirement must appear in the tree.
- "other" is ALWAYS an object like {"other": "placement exam"}, never the bare
  string "other". Only use it for paths the sentence actually names; never add
  "permission of the instructor" unless the sentence says it.

Examples:
Sentence: "STAT 31100."
{"requirement": "STAT 31100", "conditions": [], "uncertain": false}

Sentence: "(MATH 15000 with a C or better) or MATH 15100."
{"requirement": {"any": ["MATH 15000", "MATH 15100"]},
 "conditions": ["C or better in MATH 15000"], "uncertain": false}

Sentence: "STAT 21200 and STAT 21300 or STAT 21350."
{"requirement": {"all": ["STAT 21200", {"any": ["STAT 21300", "STAT 21350"]}]},
 "conditions": [], "uncertain": true}

Sentence: "MATH 12400 or MATH 12550 with a C or better, AND coreq MATH 14000; or appropriate score on placement exam. Only open to Macaulay students."
{"requirement": {"any": ["MATH 12400", "MATH 12550", {"other": "placement exam"}]},
 "conditions": ["C or better", "corequisite: MATH 14000", "Only open to Macaulay students"],
 "uncertain": false}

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
      (sometimes 3-4 times) -> keep one copy (the last, with its restriction).
    - "CSCI 12700 or equivalent, and; MATH ..." -> the ";" after "and" made the
      model split the rule in the wrong place, so drop it.
    - "or equivalent" can't be checked and the model kept turning it into a
      fake course ("OR EQUIVALENT"), so remove it.
    - "MATH 10100/MATH 101EN" means either one, but the model read "/" as AND,
      so spell it out as "or".
    - "or or" (catalog typo) -> "or".
    """
    first, sep, _ = text.partition(".; ")
    if sep and text.count(first + ".") > 1:
        text = text[text.rindex(first + "."):]
    text = re.sub(r"\s*\bor (?:its )?equivalent\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\band;\s*", "and ", text)
    text = re.sub(r"(\b[A-Za-z]{2,5}[\s-]?\d{3,5}[A-Za-z]*)\s*/\s*(?=[A-Za-z]{2,5}[\s-]?\d)", r"\1 or ", text)
    text = re.sub(r"\bor\s+or\b", "or", text, flags=re.IGNORECASE)
    return text.strip()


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
        ids = [c for c, _, _ in ordered_ids(tree)]
        if not ids:
            # The model wrote a non-course path as a bare string
            # ("appropriate score on placement exam") instead of {"other": ...}.
            # Wrap it; logic_problems() still checks it really is in the sentence.
            return {"other": tree.strip()}
        if len(ids) > 1:
            # "MATH 15600 and MATH 26000" squeezed into one string: split it,
            # but only when it uses a single connective.
            has_and = re.search(r"\band\b", tree, re.IGNORECASE)
            has_or = re.search(r"\bor\b", tree, re.IGNORECASE)
            if bool(has_and) == bool(has_or):
                raise InvalidTree(f"several courses in one string: {tree!r}")
            return {"all" if has_and else "any": [validate(c, allowed_ids) for c in ids]}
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
        items = []
        for item in value:
            item = validate(item, allowed_ids)
            if item not in items:   # "MATH 12550 with a B- ... or MATH 12550 with a C"
                items.append(item)  # names the same course twice: keep it once
        return {key: items}
    raise InvalidTree(f"unknown key {key!r}")


# ---------------------------------------------------------------------------
# Logic checks: catch answers that are well-formed but read the sentence wrong.
# validate() only proves the tree has the right SHAPE; these compare it with
# what the sentence actually says.

WELL_FORMED_ID = re.compile(r"^[A-Z]{2,5} (?:\d{5}[A-Z]*|\d{3}[A-Z]+)$")
RESTRICTION = re.compile(
    r"only open|not open|not credited|early college|macaulay|honors|cohort|"
    r"\bmajors?\b|\bprogram\b|or better|\bgrade\b", re.IGNORECASE)


def logic_text(text):
    """The part of the sentence that is actually the prerequisite rule:
    restrictions, corequisites and grade requirements removed."""
    t = re.sub(r"\b(?:not open|not credited|only open)\b[^.;]*", " ", text, flags=re.IGNORECASE)
    t = re.sub(r",?\s*\band\s+co-?req(?:uisite)?s?\b[^.;,]*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bco-?req(?:uisite)?s?\b[^.;,]*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r",?\s*(?:all|both)?\s*with (?:a )?(?:grade of )?[A-F][+\-?]?\s*or better"
               r"(?: in (?:each|all|both) courses?)?", " ", t, flags=re.IGNORECASE)
    # "(MATH 15000 with a C or better) or MATH 15100": brackets around a single
    # course don't group anything, so drop them.
    return re.sub(r"\(([^()]*)\)",
                  lambda m: m.group(1) if len(ordered_ids(m.group(1))) <= 1 else m.group(0), t)


def ordered_ids(text):
    """Course IDs in reading order with their positions: [(id, start, end)]."""
    out, last_dept = [], None
    for m in COURSE_ID_RE.finditer(text):
        dept, num, bare = m.groups()
        if dept and dept.upper() in NOT_DEPTS:
            dept, bare = "", num if len(num) == 5 and num.isdigit() else ""
        if dept:
            last_dept = dept.upper()
            out.append((normalize_course_id(f"{dept} {num}"), m.start(), m.end()))
        elif bare and last_dept:
            out.append((normalize_course_id(f"{last_dept} {bare}"), m.start(), m.end()))
    return out


def adjacent_pairs(text):
    """Neighbouring courses joined only by 'or' (or_pairs) or only by 'and'
    (and_pairs). 'A or B' means A and B can never sit together in an AND group."""
    ids = ordered_ids(text)
    or_pairs, and_pairs = set(), set()
    for (a, _, end), (b, start, _) in zip(ids, ids[1:]):
        between = text[end:start]
        if re.search(r"[().;]", between):
            continue
        has_or = re.search(r"\bor\b", between, re.IGNORECASE)
        has_and = re.search(r"\band\b", between, re.IGNORECASE)
        if has_or and not has_and:
            or_pairs.add(frozenset((a, b)))
        elif has_and and not has_or:
            and_pairs.add(frozenset((a, b)))
    return or_pairs, and_pairs


def is_ambiguous(text):
    """'A and B or C' with no parentheses: two readings are possible."""
    t = re.sub(r"\([^)]*\)", " ", logic_text(text))
    return bool(re.search(r"\band\b", t, re.IGNORECASE) and re.search(r"\bor\b", t, re.IGNORECASE))


def move_restrictions(tree, conditions):
    """Pull 'other' nodes that are really restrictions or grades out of the
    tree and into conditions. Returns the simplified tree (or None)."""
    if isinstance(tree, str):
        return tree
    (key, value), = tree.items()
    if key == "other":
        if RESTRICTION.search(value):
            conditions.append(value)
            return None
        return tree
    kept = [t for t in (move_restrictions(item, conditions) for item in value) if t is not None]
    if not kept:
        return None
    return kept[0] if len(kept) == 1 else {key: kept}


def tree_courses(tree):
    if isinstance(tree, str):
        return [tree]
    (key, value), = tree.items()
    return [] if key == "other" else [c for item in value for c in tree_courses(item)]


def groups(tree):
    """Every all/any group in the tree, with the courses directly inside it."""
    if isinstance(tree, str) or "other" in tree:
        return []
    (key, value), = tree.items()
    direct = {item for item in value if isinstance(item, str)}
    return [(key, direct)] + [g for item in value for g in groups(item)]


def others(tree):
    if isinstance(tree, str):
        return []
    (key, value), = tree.items()
    return [value] if key == "other" else [o for item in value for o in others(item)]


def logic_problems(tree, text):
    """Reasons the tree disagrees with the sentence (empty list = looks right)."""
    problems = []
    courses = tree_courses(tree)
    rule = logic_text(text)

    bad_ids = sorted({c for c in courses if not WELL_FORMED_ID.match(c)})
    if bad_ids:
        problems.append(f"malformed course ID {bad_ids} (catalog typo?)")
    dupes = sorted({c for c in courses if courses.count(c) > 1})
    if dupes:
        problems.append(f"course listed twice {dupes}")

    needed = {c for c, _, _ in ordered_ids(rule) if WELL_FORMED_ID.match(c)}
    missing = sorted(needed - set(courses))
    if missing:
        problems.append(f"dropped course {missing}")

    for desc in others(tree):
        if any(c in needed for c, _, _ in ordered_ids(desc)):
            problems.append(f"course hidden inside 'other': {desc!r}")
        words = [w for w in re.findall(r"[A-Za-z]{5,}", desc)]
        if words and not any(re.search(rf"\b{re.escape(w)}", text, re.IGNORECASE) for w in words):
            problems.append(f"invented path {desc!r} (not in the sentence)")

    or_pairs, and_pairs = adjacent_pairs(rule)
    for key, direct in groups(tree):
        if key == "all":
            for pair in or_pairs:
                if pair <= direct:
                    problems.append(f"'or' read as AND: {sorted(pair)}")
        else:
            for pair in and_pairs:
                if pair <= direct:
                    problems.append(f"'and' read as OR: {sorted(pair)}")
    return problems


def parse_prereq(text, llm=call_ollama, retries=1):
    """Convert one sentence. Always returns a dict:
       {"status": "ok", "tree": ..., "conditions": [...], "uncertain": bool}
    or {"status": "rejected", "reason": "...", "raw": "..."}.
    If an answer is rejected, the model gets the reason and `retries` more
    tries; the same checks apply to every try. `attempts` says how many it took.
    `llm` can be swapped for a fake in tests."""
    text = clean_text(text)
    prompt = text
    for attempt in range(1, retries + 2):
        result = _parse_once(text, llm(prompt))
        result["attempts"] = attempt
        if result["status"] == "ok":
            return result
        prompt = (f"{text}\n\nYour previous answer was rejected because: "
                  f"{result['reason']}. Answer again for the same sentence "
                  f"and fix that mistake.")
    return result


def _parse_once(text, raw):
    """Check one raw LLM answer for a cleaned sentence."""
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
    tree = move_restrictions(tree, conditions)
    if tree is None:
        return {"status": "rejected", "reason": "no course requirement left after "
                "removing restrictions", "raw": raw}
    problems = logic_problems(tree, text)
    if problems:
        return {"status": "rejected", "reason": "; ".join(problems), "raw": raw}
    # The model almost never admits doubt, so the code decides: "A and B or C"
    # with no parentheses has two readings, and the tree is only a best guess.
    uncertain = bool(answer.get("uncertain", False)) or is_ambiguous(text)
    return {"status": "ok", "tree": tree, "conditions": conditions,
            "uncertain": uncertain}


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
