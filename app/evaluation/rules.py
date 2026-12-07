from __future__ import annotations

from dataclasses import dataclass
import re

from ._common import course_id

GRADE_ORDER = {g: i for i, g in enumerate(
    ("F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"))}
COURSE_PATTERN = re.compile(r"\b[A-Za-z]{2,}\s*[- ]\s*\d{3,5}[A-Za-z]*\b")
GRADE_PATTERN = re.compile(
    r"(?:all\s+|both\s+)?with\s+(?:a\s+)?(?:minimum\s+)?(?:grade\s+(?:of\s+)?)?"
    r"([ABCDF][+-]?)\s+or\s+(?:better|higher)(?:\s+in\s+each\s+course)?", re.I)
SHORT_GRADE_PATTERN = re.compile(r"w/\s*([ABCDF][+-]?)\s+or\s+better", re.I)


@dataclass
class Evidence:
    value: bool | None
    reasons: list[str]
    unknowns: list[str]


def combine(items: list[Evidence], operator: str = "all") -> Evidence:
    values = [i.value for i in items]
    if operator == "all":
        value = False if False in values else None if None in values else True
    else:
        value = True if True in values else None if None in values else False
    # Unused OR alternatives do not make a satisfied disjunction uncertain.
    relevant = [] if operator == "any" and value is True else items
    return Evidence(value, [r for i in relevant for r in i.reasons],
                    [r for i in relevant for r in i.unknowns])


def unknown(message: str) -> Evidence:
    return Evidence(None, [], [message])


def _leaves(rule) -> set[str]:
    if isinstance(rule, str):
        cid = course_id(rule)
        return {cid} if cid else set()
    if isinstance(rule, dict):
        return {c for key in ("all", "any") for child in rule.get(key, [])
                for c in _leaves(child)} if all(
                    isinstance(rule.get(k, []), list) for k in ("all", "any")) else set()
    return set()


def _leaf(cid: str, available: set[str], grades: dict, minimum: str | None) -> Evidence:
    if cid not in available:
        return Evidence(False, [f"{cid} has not been completed/selected in the permitted period."], [])
    if minimum is None:
        return Evidence(True, [], [])
    grade = grades.get(cid)
    grade = grade.strip().upper() if isinstance(grade, str) else None
    if grade not in GRADE_ORDER:
        return unknown(f"{cid} needs a known letter grade of {minimum} or better.")
    if GRADE_ORDER[grade] < GRADE_ORDER[minimum]:
        return Evidence(False, [f"{cid} grade {grade} is below {minimum}."], [])
    return Evidence(True, [], [])


def _text_evidence(text, tree: dict, available: set[str], grades: dict) -> Evidence:
    if not isinstance(text, str):
        return unknown("Rule text is malformed.")
    if not text.strip():
        return Evidence(True, [], [])
    leaves = _leaves(tree)
    matches = list(GRADE_PATTERN.finditer(text)) + list(SHORT_GRADE_PATTERN.finditer(text))
    parts = []
    residue = text
    if matches:
        thresholds = {m.group(1).upper() for m in matches}
        # Do not guess the scope of a local grade clause in a multi-course tree.
        global_scope = bool(re.search(r"\b(all|both|each)\b", text, re.I)) or len(leaves) == 1
        if len(thresholds) == 1 and global_scope and leaves:
            minimum = next(iter(thresholds))
            # Evaluate the tree with grades, preserving its OR alternatives.
            parts.append(evaluate_rule(tree, available, grades, minimum))
        else:
            parts.append(unknown("Grade clauses have ambiguous scope or multiple thresholds."))
        residue = GRADE_PATTERN.sub(" ", residue)
        residue = SHORT_GRADE_PATTERN.sub(" ", residue)
    # Bare course prose and connectors duplicate the structured tree. Everything
    # else (placement, consent, cohort, proficiency, waivers, etc.) needs evidence.
    referenced = {course_id(m.group()) for m in COURSE_PATTERN.finditer(residue)}
    if referenced - leaves:
        parts.append(unknown("Source text names courses absent from the structured rule."))
    residue = COURSE_PATTERN.sub(" ", residue)
    for cid in leaves:
        number = cid.split()[1]
        residue = re.sub(rf"\b{re.escape(number)}\b", " ", residue)
    residue = re.sub(r"\b(?:prerequisites?|prereqs?|prerequsite|corequisites?|and|or|all|both|each)\b",
                     " ", residue, flags=re.I)
    residue = re.sub(r"[\s,.;:()&/]+", "", residue)
    if residue:
        parts.append(unknown("Source text contains conditions not verified by the structured rule."))
    return combine(parts)


def evaluate_rule(rule, available: set[str], grades: dict, minimum: str | None = None) -> Evidence:
    """True, False, or None, with definite failures and unknown evidence retained."""
    if isinstance(rule, str):
        cid = course_id(rule)
        return _leaf(cid, available, grades, minimum) if cid else unknown("Unsupported course leaf.")
    if not isinstance(rule, dict):
        return unknown("Null, malformed, or unsupported academic rule.")
    parts = []
    dual_operator = "all" in rule and "any" in rule
    if dual_operator:
        parts.append(unknown("A rule node must have exactly one all/any operator."))
    for operator in ("all", "any"):
        if operator in rule:
            children = rule[operator]
            if not isinstance(children, list):
                parts.append(unknown(f"{operator} must contain a list."))
            elif operator == "any" and (not children or dual_operator):
                # Empty any is unsupported evidence, never confirmed absence.
                # A malformed dual node can still retain definite all failures.
                parts.append(unknown("Empty or ambiguous any expression."))
            else:
                branch = combine([evaluate_rule(c, available, grades, minimum) for c in children], operator)
                if branch.value is False and not branch.reasons:
                    branch.reasons.append("No alternative in the rule is satisfied.")
                parts.append(branch)
    if not parts:
        return unknown("Text-only or empty rules require explicit structured evidence.")
    if set(rule) - {"all", "any", "text"}:
        parts.append(unknown("Unsupported fields in academic rule."))
    if "text" in rule:
        tree = {k: v for k, v in rule.items() if k in ("all", "any")}
        parts.append(_text_evidence(rule["text"], tree, available, grades))
    return combine(parts)
