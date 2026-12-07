from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

from app.planning import normalize_course_id


@dataclass(frozen=True)
class Evidence:
    status: bool | None
    reasons: tuple[str, ...] = ()


def combine(items: list[Evidence], *, any_of: bool = False) -> Evidence:
    statuses = [item.status for item in items]
    if any_of:
        status = True if True in statuses else (None if None in statuses else False)
    else:
        status = False if False in statuses else (None if None in statuses else True)
    reasons = () if status is True else tuple(dict.fromkeys(
        reason for item in items if item.status is not True for reason in item.reasons
    ))
    return Evidence(status, reasons)


_COURSE = re.compile(r"\b([A-Za-z]{2,})\s+(\d{3,5}[A-Za-z]*)\b")
_GRADE = re.compile(r"\b([A-DF][+-]?)\s+or\s+(?:better|higher)\b", re.I)
_GRADE_VALUES = {grade: rank for rank, grade in enumerate(
    ("F", "D-", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+")
)}


def _leaves(rule: Any) -> set[str]:
    if isinstance(rule, str):
        try:
            return {normalize_course_id(rule)}
        except (ValueError, TypeError):
            return set()
    if isinstance(rule, dict):
        return {leaf for key in ("all", "any")
                if isinstance(rule.get(key), list)
                for child in rule[key] for leaf in _leaves(child)}
    return set()


def _tree(rule: Any, available: set[str], grades: Mapping[str, str],
          floors: Mapping[str, str]) -> Evidence:
    if isinstance(rule, str):
        try:
            cid = normalize_course_id(rule)
        except (ValueError, TypeError):
            return Evidence(None, ("malformed course condition",))
        if cid not in available:
            return Evidence(False, (f"missing {cid}",))
        if cid not in floors:
            return Evidence(True)
        grade = str(grades.get(cid, "")).strip().upper()
        if grade not in _GRADE_VALUES:
            return Evidence(None, (f"unknown grade for {cid}; minimum {floors[cid]}",))
        if _GRADE_VALUES[grade] < _GRADE_VALUES[floors[cid]]:
            return Evidence(False, (f"{cid} grade {grade} below minimum {floors[cid]}",))
        return Evidence(True)
    if not isinstance(rule, dict):
        return Evidence(None, ("unconfirmed or malformed academic rule",))
    keys = [key for key in ("all", "any") if key in rule]
    if len(keys) != 1 or not isinstance(rule.get(keys[0]), list):
        # Preserve known failures even when another part of a conjunction is bad.
        known = [_tree(child, available, grades, floors)
                 for child in rule.get("all", [])] if isinstance(rule.get("all"), list) else []
        return combine(known + [Evidence(None, ("malformed or text-only academic rule",))])
    key = keys[0]
    if key == "any" and not rule[key]:
        return Evidence(None, ("empty any condition is malformed",))
    result = combine([_tree(child, available, grades, floors) for child in rule[key]],
                     any_of=key == "any")
    if set(rule) - {key, "text"}:
        result = combine([result, Evidence(None, ("unsupported academic-rule fields",))])
    return result


def _text_evidence(text: Any, rule: Any, available: set[str],
                   grades: Mapping[str, str]) -> Evidence:
    if not isinstance(text, str):
        return Evidence(None, ("malformed source text",))
    if not text.strip():
        return Evidence(True)
    leaves = _leaves(rule)
    mentions = [(match, normalize_course_id(" ".join(match.groups())))
                for match in _COURSE.finditer(text)]
    grade_matches = list(_GRADE.finditer(text))
    floors: dict[str, str] = {}
    issues: list[Evidence] = []
    # Explicit exclusions can be known violations even when the remaining text
    # cannot be interpreted. Other placement/permission/cohort text stays unknown.
    for match in re.finditer(
        r"(?:not\s+open|not\s+credited)[^.]*?(?:taken|passed|credit\s+for|completed)\s+([^.]+)",
        text, re.I,
    ):
        excluded = {normalize_course_id(" ".join(m.groups()))
                    for m in _COURSE.finditer(match.group(1))}
        if excluded & available:
            issues.append(Evidence(False, ("source exclusion for " + ", ".join(sorted(excluded & available)),)))
    for match in grade_matches:
        floor = match.group(1).upper()
        prefix = text[:match.start()]
        # A single-course rule or an explicit all/each scope is unambiguous.
        if len(leaves) == 1 or re.search(r"\ball\s+with\s+(?:a\s+)?(?:grade\s+of\s+)?$", prefix, re.I) or re.search(
            r"\bin\s+each\s+course\b", text[match.end():], re.I
        ):
            targets = leaves
        else:
            preceding = [(m, cid) for m, cid in mentions if m.end() <= match.start()]
            last, cid = preceding[-1] if preceding else (None, None)
            gap = prefix[last.end():] if last else ""
            if last and re.fullmatch(r"\s*(?:with|w/)?\s*(?:a\s+)?(?:minimum\s+)?(?:grade\s+of\s+)?", gap, re.I):
                targets = {cid} & leaves
                if len(leaves) > 1:
                    issues.append(Evidence(None, ("ambiguous minimum-grade scope",)))
            else:
                targets = set()
                issues.append(Evidence(None, ("unresolved minimum-grade scope",)))
        for cid in targets:
            if cid not in floors or _GRADE_VALUES[floor] > _GRADE_VALUES[floors[cid]]:
                floors[cid] = floor
    if floors:
        issues.append(_tree(rule, available, grades, floors))
    if {cid for _, cid in mentions} - leaves:
        issues.append(Evidence(None, ("source courses not fully represented in rule tree",)))
    # Recognize only course/connective boilerplate and the supported minimum-grade
    # phrase. Residual natural language may impose additional restrictions.
    residual = _COURSE.sub(" ", text)
    residual = _GRADE.sub(" ", residual)
    residual = re.sub(r"\b(?:prerequisites?|prereqs?|prerequsite|and|or|all|both|with|a|an|grade|grades|of|in|each|course)\b|w/", " ", residual, flags=re.I)
    residual = re.sub(r"[\s.,;:()&/]+", "", residual)
    if residual:
        issues.append(Evidence(None, ("unresolved source text: " + text,)))
    return combine(issues)


def evaluate_rule(rule: Any, available: set[str], grades: Mapping[str, str]) -> Evidence:
    """Return true/false/unknown; known all-branch failures dominate unknowns.

    Grade-qualified alternatives are checked with the same all/any tree. Text-only
    rules remain unknown even when their prose looks like a course expression.
    """
    tree = _tree(rule, available, grades, {})
    if not isinstance(rule, dict):
        return tree
    evidence = [tree]
    if "text" in rule:
        evidence.append(_text_evidence(rule["text"], rule, available, grades))
    # Check source text attached at nested nodes as well as the root.
    for key in ("all", "any"):
        if isinstance(rule.get(key), list):
            nested = [evaluate_rule(child, available, grades) for child in rule[key]]
            if nested:
                evidence.append(combine(nested, any_of=key == "any"))
    return combine(evidence)
