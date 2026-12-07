from __future__ import annotations

import re


_COURSE_ID = re.compile(r"([A-Z]{2,8})\s*([0-9]{5}|[0-9]{3}(?:[A-Z]{2})?)", re.ASCII)
_NONCOURSE_LABELS = frozenset({"GPA", "GRADE", "GRADES", "SCORE", "CREDIT", "CREDITS", "LEVEL"})


def _canonical_course_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    match = _COURSE_ID.fullmatch(value.strip().upper())
    if match is None:
        return None
    subject, number = match.groups()
    if subject in _NONCOURSE_LABELS:
        return None
    if len(number) == 3:
        number += "00"
    return f"{subject} {number}"


def _valid_tree(tree: object, ancestors: set[int]) -> bool:
    if tree is None:
        return True
    if isinstance(tree, str):
        return _canonical_course_id(tree) is not None
    if type(tree) is not dict or len(tree) != 1:
        return False
    operator = next(iter(tree))
    if operator not in ("all", "any"):
        return False
    children = tree[operator]
    if type(children) is not list or (operator == "any" and not children):
        return False
    identity = id(tree)
    if identity in ancestors:
        return False
    ancestors.add(identity)
    try:
        return all(_valid_tree(child, ancestors) for child in children)
    finally:
        ancestors.remove(identity)


def _evaluate(tree: object, completed: set[str]) -> bool | None:
    if tree is None:
        return None
    if isinstance(tree, str):
        return _canonical_course_id(tree) in completed
    operator, children = next(iter(tree.items()))
    values = [_evaluate(child, completed) for child in children]
    if operator == "all":
        if False in values:
            return False
        return None if None in values else True
    if True in values:
        return True
    return None if None in values else False


def evaluate_prerequisite(tree: object, completed_passed: object) -> bool | None:
    """Return True, False, or None for a recursive course-only requirement.

    ``completed_passed`` must be a set, frozenset, list, or tuple of course-ID
    strings. Case, surrounding whitespace, omitted subject/number spacing,
    and three-digit numeric shorthand are canonicalized on both sides.
    Alphanumeric numbers such as MATH 101EN retain their suffix. Invalid IDs,
    grade mappings, malformed shapes, cycles, and excessive nesting return
    None rather than implying eligibility. An explicit ``{"all": []}`` is
    true; null and an empty OR are unknown. Inputs are never modified.
    """
    try:
        if not _valid_tree(tree, set()):
            return None
        if not isinstance(completed_passed, (set, frozenset, list, tuple)):
            return None
        completed = set()
        for value in completed_passed:
            canonical = _canonical_course_id(value)
            if canonical is None:
                return None
            completed.add(canonical)
        return _evaluate(tree, completed)
    except RecursionError:
        return None
