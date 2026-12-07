from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import math
from typing import Any

from app.planning import normalize_course_id


def record(value: Any) -> dict | None:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "model_dump"):
        result = value.model_dump()
        return dict(result) if isinstance(result, Mapping) else None
    return None


def course_id(value: Any) -> str | None:
    try:
        return normalize_course_id(value) if isinstance(value, str) else None
    except ValueError:
        return None


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def issue(issues: list, code: str, message: str, severity: str = "error", **context):
    issues.append({"code": code, "severity": severity, "message": message, **context})


def status(issues: list) -> str:
    if any(i["severity"] == "error" for i in issues):
        return "invalid"
    if any(i["severity"] == "unknown" for i in issues):
        return "indeterminate"
    return "valid"


def course_set(values: Any, issues: list, field: str) -> set[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        issue(issues, "malformed_course_list", f"{field} must be a course collection.", field=field)
        return set()
    result = set()
    for value in values:
        cid = course_id(value)
        if cid is None:
            issue(issues, "invalid_course_id", f"Invalid course ID in {field}.", field=field)
        else:
            result.add(cid)
    return result


def course_map(values: Any, issues: list, field: str) -> dict:
    if not isinstance(values, Mapping):
        issue(issues, "malformed_evidence", f"{field} must be a course-keyed mapping.", field=field)
        return {}
    result = {}
    for key, value in values.items():
        cid = course_id(key)
        if cid is None:
            issue(issues, "invalid_course_id", f"Invalid course ID in {field}.", field=field)
        elif cid in result:
            issue(issues, "duplicate_evidence", f"Duplicate normalized course in {field}.", course_id=cid)
        else:
            result[cid] = value
    return result
