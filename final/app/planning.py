from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "scoped"


def normalize_course_id(value: str) -> str:
    match = re.fullmatch(r"\s*([A-Za-z]+)[\s-]*(\d+)([A-Za-z]*)\s*", value)
    if not match:
        raise ValueError(f"Invalid course ID: {value!r}")
    subject, number, suffix = match.groups()
    if len(number) == 3 and not suffix:
        number += "00"
    return f"{subject.upper()} {number}{suffix.upper()}"


@dataclass(frozen=True)
class CourseSelection:
    course_id: str
    section_ids: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "course_id", normalize_course_id(self.course_id))
        object.__setattr__(self, "section_ids", tuple(str(s) for s in self.section_ids))


@dataclass(frozen=True)
class Schedule:
    term: str
    selections: tuple[CourseSelection, ...] = ()
    method: str = "unspecified"
    score: float | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "selections", tuple(self.selections))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PlanningInput:
    term: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    completed: frozenset[str] = frozenset()
    min_credits: float = 0
    max_credits: float = 18
    prefs: dict[str, Any] = field(default_factory=dict)
    completed_grades: dict[str, str] = field(default_factory=dict)
    completed_credits: dict[str, float] = field(default_factory=dict)
    # Explicit academic evidence, course -> rule-field -> expression. Never infer
    # these overrides from a null. Same all/any grammar as the datasets.
    academic_rules: dict[str, dict[str, Any]] = field(default_factory=dict)
    allow_unknown_rules: bool = False

    def __post_init__(self):
        if not (0 <= self.min_credits <= self.max_credits):
            raise ValueError("Require 0 <= min_credits <= max_credits")
        if not re.fullmatch(r"20\d{2}-(spring|summer|fall|winter)", self.term):
            raise ValueError("Use canonical term, e.g. 2026-fall")
        for key in ("required", "optional"):
            object.__setattr__(self, key, tuple(normalize_course_id(c) for c in getattr(self, key)))
        object.__setattr__(self, "completed", frozenset(normalize_course_id(c) for c in self.completed))
        for key in ("completed_grades", "completed_credits", "academic_rules"):
            object.__setattr__(self, key, {normalize_course_id(c): v for c, v in getattr(self, key).items()})

    @classmethod
    def from_request(cls, request: Any, **extra) -> "PlanningInput":
        """Accept Carlos's PlanningRequest or its dict, without importing Pydantic."""
        raw = request.model_dump() if hasattr(request, "model_dump") else dict(request)
        raw.update(extra)
        return cls(**raw)


def load_catalog(term: str, data_dir: str | Path = DATA_DIR) -> dict[str, dict]:
    """Load the unmodified real files. Course and section term identity is retained."""
    manifest_path = Path(data_dir) / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        terms = manifest.get("terms", {})
        if isinstance(terms, dict) and any("raw_tables" in row for row in terms.values()):
            from app.rl_data import CourseDataStore
            return CourseDataStore(data_dir).catalog(term)
    catalog = {}
    for path in sorted(Path(data_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("term") != term:
            continue
        for original in data["courses"]:
            course = dict(original)
            course.setdefault("term", term)
            cid = normalize_course_id(course["course_id"])
            if cid in catalog:
                raise ValueError(f"Duplicate course in catalog: {cid}")
            catalog[cid] = course
    if not catalog:
        raise ValueError(f"No courses for {term}")
    return catalog
