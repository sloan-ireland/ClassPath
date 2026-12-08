from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
from typing import Callable, Mapping

from app.planning import DATA_DIR, normalize_course_id


def copy_catalog(records: Mapping[str, dict]) -> dict[str, dict]:
    """Accept offline or course_source.build_courses output without reinterpreting it.

    All fields (including unknown fields, nested evidence, missing keys and nulls)
    survive. Only lookup keys are canonicalized. No rule or time is inferred.
    """
    result = {}
    for raw_id, record in records.items():
        cid = normalize_course_id(raw_id)
        if cid in result:
            raise ValueError(f"Duplicate canonical course: {cid}")
        if not isinstance(record, Mapping):
            raise ValueError(f"Course {cid} must be a mapping")
        result[cid] = deepcopy(dict(record))
    return result


def _section_override_rules(course_id: str, overrides: object) -> dict:
    if not isinstance(overrides, dict) or set(overrides) != {"prerequisites"}:
        return {"section_academic_rules": {"unknown": "Uninterpreted source dependency_overrides"}}
    text = overrides["prerequisites"]
    if not isinstance(text, str):
        return {"section_academic_rules": {"unknown": "Uninterpreted section prerequisite"}}
    text = " ".join(text.split())
    early_college = text.endswith(" Early College Initiative")
    if early_college:
        text = text.removesuffix(" Early College Initiative")
    reviewed = {
        "MATH 15500": (
            "(MATH 15000 with a C or better) or MATH 15100.",
            ["MATH 15000", "MATH 15100"],
            [],
        ),
        "STAT 21300": (
            "MATH 12400 or MATH 12500 or MATH 12550, or appropriate score on Hunter Math Placement Exam.",
            ["MATH 12400", "MATH 12500", "MATH 12550"],
            [],
        ),
        "MATH 12550": (
            "Math 10100/MATH 101EN with a grade of B- or better OR MATH 10150 with a grade of C or better; "
            "or the appropriate score on the Hunter Math Placement Exam. Not open to students who have taken MATH 12500.",
            ["MATH 10100", "MATH 101EN", "MATH 10150"],
            ["MATH 12500"],
        ),
    }
    expected = reviewed.get(course_id)
    if expected is None or text != expected[0]:
        return {"section_academic_rules": {"unknown": "Unreviewed section prerequisite text"}}
    # Reviewed course-only rules omit grades and placement pathways under the RL scope.
    result = {"prerequisites": {"any": list(expected[1])}}
    if expected[2]:
        result["excluded_completed_courses"] = list(expected[2])
    if early_college:
        result["section_academic_rules"] = {"unknown": "Early College Initiative eligibility unconfirmed"}
    return result


def normalize_catalog(term, tables, rules):
    def index(rows, key, term_key):
        result = {}
        for row in rows:
            if row.get(term_key) != term:
                raise ValueError(f"Term mismatch in {key}")
            identity = row[key]
            if key == "course_id":
                identity = normalize_course_id(identity)
            if identity in result:
                raise ValueError(f"Duplicate {key}: {identity}")
            result[identity] = row
        return result

    courses = index(tables["courses"], "course_id", "term_id")
    sections = index(tables["sections"], "section_id", "term_id")
    structured = index(rules, "course_id", "term")
    if set(courses) != set(structured) or set(index(tables["terms"], "term_id", "term_id")) != {term}:
        raise ValueError("Scoped course/rule/term identity mismatch")
    meetings = {sid: [] for sid in sections}
    seen = set()
    for row in tables["meetings"]:
        sid = row["section_id"]
        identity = (sid, row["meeting_index"])
        if sid not in sections or identity in seen:
            raise ValueError(f"Unknown section or duplicate meeting: {identity}")
        seen.add(identity)
        meetings[sid].append(row)

    def course_rule(value):
        # Never pass source prose or grade conditions into the runtime rule.
        if value is None:
            return None
        if isinstance(value, str) and re.fullmatch(r"[A-Z]{2,8} (?:\d{5}|\d{3}[A-Z]{2})", value):
            return value
        if isinstance(value, dict) and len(value) == 1:
            op = next(iter(value))
            if op in {"all", "any"} and isinstance(value[op], list):
                return {op: [course_rule(child) for child in value[op]]}
        return None

    def time(value):
        if isinstance(value, str) and re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d(?::00)?", value):
            return value[:5]
        return None

    records = {}
    for cid, row in courses.items():
        low, high = row.get("credits_min"), row.get("credits_max")
        records[cid] = {"course_id": cid, "term": term, "title": row.get("title"),
            "credits": low if low == high and not isinstance(low, bool) else None,
            "required_components": deepcopy(row.get("required_components")),
            "prerequisites": course_rule(structured[cid].get("prerequisites")),
            "corequisites": course_rule(structured[cid].get("corequisites")),
            "sections": [], "source_evidence": {"course": deepcopy(row),
                "structured": deepcopy(structured[cid])}}
        if "corequisites" not in structured[cid]:
            del records[cid]["corequisites"]
        elif structured[cid]["corequisites"] is not None and records[cid]["corequisites"] is None:
            records[cid]["corequisites"] = {"all": [None]}
        if row.get("pre_or_corequisites"):
            records[cid]["pre_or_corequisites"] = None
    for sid, row in sections.items():
        cid = normalize_course_id(row["course_id"])
        if cid not in records:
            raise ValueError(f"Section references unknown course: {cid}")
        rows = sorted(meetings[sid], key=lambda m: m["meeting_index"])
        kinds = {m.get("schedule_type") for m in rows}
        kind = next(iter(kinds)) if len(kinds) == 1 else "unknown"
        runtime = [{"days": deepcopy(m.get("days")), "start": time(m.get("start_time")),
                    "end": time(m.get("end_time"))} for m in rows]
        # Invalid async timestamps and overnight offsets must not become free time.
        if any(m.get("end_day_offset") != 0 or (
                kind == "asynchronous" and (m.get("days") or m.get("start_time") is not None
                                            or m.get("end_time") is not None)) for m in rows):
            kind = "unknown"
        section = {"id": sid, "term": term, "type": row.get("type"),
            "schedule_type": kind, "meetings": runtime,
            "source_evidence": {"section": deepcopy(row), "meetings": deepcopy(rows)}}
        if row.get("dependency_overrides"):
            section.update(_section_override_rules(cid, row["dependency_overrides"]))
        records[cid]["sections"].append(section)
    return records


class CourseDataStore:
    """Load each term once per store, with defensive copies at public boundaries.

    Supply already-materialized backend records through ``catalogs``. A custom
    loader must be offline; the default reads local JSON only. Training receives
    the materialized mapping, never this loader on an individual step.
    """

    def __init__(self, data_dir: str | Path = DATA_DIR, *,
                 catalogs: Mapping[str, Mapping[str, dict]] | None = None,
                 loader: Callable[[str], Mapping[str, dict]] | None = None):
        self.data_dir = Path(data_dir).resolve()
        self._sources = {}
        self._loader = loader or self._load_offline
        self._cache = {term: copy_catalog(records) for term, records in (catalogs or {}).items()}
        self._lock = RLock()

    def _load_offline(self, term):
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            terms = manifest.get("terms", {})
            if isinstance(terms, dict) and any("raw_tables" in row for row in terms.values()):
                return self._load_scoped(term, manifest)
        records, sources = {}, []
        for path in sorted(self.data_dir.glob("*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            if document.get("term") != term:
                continue
            # Retain document-level timezone, assumptions and any future fields,
            # as well as original records before supplying the default term.
            sources.append({"path": str(path.resolve()), "document": deepcopy(document)})
            for original in document["courses"]:
                record = deepcopy(original)
                record.setdefault("term", term)
                cid = normalize_course_id(record["course_id"])
                if cid in records:
                    raise ValueError(f"Duplicate canonical course: {cid}")
                records[cid] = record
        if not records:
            raise ValueError(f"No courses for {term}")
        self._sources[term] = sources
        return records

    def _load_scoped(self, term, manifest):
        """Pure runtime join of the scoped tables; source rows stay untouched."""
        if term not in manifest["terms"]:
            raise ValueError(f"No courses for {term}")
        spec = manifest["terms"][term]
        documents = {}

        def read(name):
            path = (self.data_dir / name).resolve()
            if not path.is_relative_to(self.data_dir):
                raise ValueError(f"Table path outside data directory: {name}")
            raw = path.read_bytes()
            expected = manifest.get("files", {}).get(name, {})
            def matches(data):
                return (("sha256" not in expected or hashlib.sha256(data).hexdigest() == expected["sha256"])
                        and ("bytes" not in expected or len(data) == expected["bytes"]))

            if not matches(raw) and not (b"\r\n" in raw and matches(raw.replace(b"\r\n", b"\n"))):
                raise ValueError(f"Manifest file mismatch: {name}")
            rows = json.loads(raw)
            documents[name] = rows
            return rows

        tables = {key: read(name) for key, name in spec["raw_tables"].items()}
        rules = read(spec["structured_prerequisites"])

        records = normalize_catalog(term, tables, rules)
        self._sources[term] = [{"path": str(self.data_dir / "manifest.json"), "document": deepcopy(manifest)}]
        self._sources[term].extend({"path": str(self.data_dir / name), "document": deepcopy(rows)}
                                   for name, rows in documents.items())
        return records

    def catalog(self, term: str) -> dict[str, dict]:
        with self._lock:
            if term not in self._cache:
                self._cache[term] = copy_catalog(self._loader(term))
            return deepcopy(self._cache[term])

    def materialize(self, terms) -> dict[str, dict[str, dict]]:
        return {term: self.catalog(term) for term in sorted(set(terms))}

    def evidence(self, term: str) -> list[dict]:
        """Original local documents, including document-level uncertainty notes.

        Materialized backend/custom-loader records carry evidence within their
        records; no source document is invented for those sources.
        """
        self.catalog(term)
        return deepcopy(self._sources.get(term, []))
