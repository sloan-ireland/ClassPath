from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Mapping

from app.planning import PlanningInput

INTRO_DONE = ("CSCI 12700", "CSCI 13500", "CSCI 15000", "CSCI 16000", "MATH 15000")


def _benchmarks():
    first = dict(term="2026-fall", required=["MATH 12550", "STAT 11300", "CSCI 12700"],
                 optional=["CSCI 15000"], completed=["MATH 12500"], min_credits=9, max_credits=15)
    return (
        ("Typical sophomore", dict(term="2026-fall", required=["CSCI 23500", "CSCI 26000", "MATH 15500"],
             optional=["CSCI 26500", "STAT 21300"], completed=INTRO_DONE, min_credits=12, max_credits=16)),
        ("First-year, many sections", first),
        ("Same, no Mon/Fri, 11am-5pm", {**first, "prefs": {"earliest_start": "11:00", "latest_end": "17:00", "avoid_days": ["Mon", "Fri"]}}),
        ("Lecture + recitation", dict(term="2026-fall", required=["CSCI 13500", "CSCI 15000"],
             completed=["CSCI 12700", "MATH 12500"], min_credits=6, max_credits=12)),
        ("Tight credit range", dict(term="2026-fall", required=["CSCI 23500"],
             optional=["CSCI 26000", "CSCI 26500", "STAT 21300", "MATH 15500"], completed=INTRO_DONE, min_credits=9, max_credits=10)),
        ("Spring 2027 sophomore", dict(term="2027-spring", required=["CSCI 23500", "CSCI 26000"],
             optional=["CSCI 26500", "MATH 15500", "STAT 21300"], completed=INTRO_DONE, min_credits=9, max_credits=15,
             prefs={"avoid_days": ["Fri"]})),
        ("Missing prereq (should fail)", dict(term="2026-fall", required=["CSCI 33500"], completed=[], min_credits=0, max_credits=18)),
        ("Two blocked courses (should fail)", dict(term="2026-fall", required=["CSCI 23500", "CSCI 26000"],
             completed=["CSCI 13500", "CSCI 15000"], min_credits=0, max_credits=18)),
    )


BENCHMARKS = _benchmarks()


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in sorted(value.items())}
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _prefs(prefs):
    result = deepcopy(prefs)
    for key in ("earliest_start", "latest_end"):
        if result.get(key) is None:
            result.pop(key, None)
    days = result.pop("avoid_days", None)
    if days:
        result["avoid_days"] = sorted(set(days))
    return result


def canonical_request(request: PlanningInput, *, benchmark=False) -> str:
    raw = asdict(request)
    for key in ("required", "optional", "completed"):
        raw[key] = sorted(set(raw[key]))
    raw["min_credits"], raw["max_credits"] = float(raw["min_credits"]), float(raw["max_credits"])
    raw["prefs"] = _prefs(raw["prefs"])
    raw["completed_grades"] = {key: str(value).strip().upper() for key, value in raw["completed_grades"].items()}
    raw["completed_credits"] = {key: float(value) for key, value in raw["completed_credits"].items()}
    if benchmark:
        # Additional grades/rules/unknown admission must not disguise a benchmark.
        raw = {key: raw[key] for key in ("term", "required", "optional", "completed", "min_credits", "max_credits", "prefs")}
    return json.dumps(_jsonable(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)


def request_fingerprint(request: PlanningInput) -> str:
    return hashlib.sha256(canonical_request(request).encode()).hexdigest()


def benchmark_identity(request: PlanningInput) -> str | None:
    key = canonical_request(request, benchmark=True)
    return next((name for name, raw in BENCHMARKS
                 if canonical_request(PlanningInput.from_request(raw), benchmark=True) == key), None)


@dataclass(frozen=True)
class RequestRecord:
    identity: str
    request: PlanningInput
    metadata: dict


def load_manifest(path: str | Path) -> tuple[RequestRecord, ...]:
    """JSON list or {requests: [...]}; paths are relative to their manifest.

    Entries are {id, request: {...}, ...metadata} or {id, request_file: "..."}.
    A bare PlanningInput-shaped object is also accepted. History lives in the
    explicit ``completed``/grades/credits fields, never inferred from metadata.
    """
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = payload.get("requests") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a request list")
    result, ids = [], set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {index} must be an object")
        identity = str(entry.get("id", f"{path.name}:{index}"))
        if identity in ids:
            raise ValueError(f"Duplicate manifest identity: {identity}")
        ids.add(identity)
        if "request_file" in entry:
            if "request" in entry:
                raise ValueError("Use either request or request_file")
            raw = json.loads((path.parent / entry["request_file"]).resolve().read_text(encoding="utf-8-sig"))
        elif "request" in entry:
            raw = entry["request"]
        else:
            raw = {key: value for key, value in entry.items() if key != "id"}
        request = PlanningInput.from_request(raw)
        benchmark = benchmark_identity(request)
        if benchmark or identity.casefold() in {name.casefold() for name, _ in BENCHMARKS}:
            raise ValueError(f"Benchmark excluded from every split: {benchmark or identity}")
        # Reject ambiguous history aliases rather than silently discarding them.
        metadata = deepcopy({k: v for k, v in entry.items() if k not in {"request", "request_file"}})
        if any(k in metadata for k in ("history", "completed", "completed_grades", "completed_credits")) and ("request" in entry or "request_file" in entry):
            raise ValueError("Put completed/history evidence inside request using PlanningInput fields")
        result.append(RequestRecord(identity, request, metadata))
    return tuple(result)


def load_splits(paths: Mapping[str, str | Path], *, base_dir: str | Path = ".") -> dict[str, tuple[RequestRecord, ...]]:
    if set(paths) != {"train", "validation", "held_out"}:
        raise ValueError("Provide separate train, validation and held_out manifests")
    splits, seen, ids = {}, {}, set()
    for split, path in paths.items():
        records = load_manifest((Path(base_dir) / path).resolve())
        for record in records:
            key = canonical_request(record.request)
            if key in seen:
                raise ValueError(f"Duplicate request in {seen[key]} and {split}: {record.identity}")
            if record.identity in ids:
                raise ValueError(f"Duplicate identity across splits: {record.identity}")
            seen[key], ids = split, ids | {record.identity}
        splits[split] = records
    return splits


def sample_requests(records, count: int, *, seed: int):
    if count < 0 or count > len(records):
        raise ValueError("Sample count must fit the split; sampling is without replacement")
    return tuple(random.Random(seed).sample(list(records), count))


def guard_learning_path(path: str | Path) -> Path:
    """Reject quarantined sources before opening them (including symlink targets)."""
    path = Path(path).resolve()
    for part in path.parts:
        token = part.casefold().replace("-", "").replace("_", "")
        if any(word in token for word in ("heldout", "audit", "witness", "answer", "solution")):
            raise ValueError(f"Quarantined path cannot be a learning input: {path}")
    return path


def _guard_learning_payload(value):
    if isinstance(value, Mapping):
        for key, child in value.items():
            _guard_learning_payload(str(key))
            _guard_learning_payload(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _guard_learning_payload(child)
    elif isinstance(value, str):
        if any(word in value.casefold() for word in
               ("witness", "answer", "solution", "feasibility", "feasible", "label")):
            raise ValueError("Learning inputs cannot contain witness/answer/feasibility labels")


def course_family(request: PlanningInput) -> frozenset[str]:
    return frozenset(request.required) | frozenset(request.optional)


def near_family(left, right) -> bool:
    """Union of required/optional: Jaccard >= .8 or one add/delete/replace."""
    union = left | right
    return (not union or len(left & right) * 5 >= len(union) * 4
            or max(len(left - right), len(right - left)) <= 1)


def load_learning_splits(paths: Mapping[str, str | Path], *, base_dir: str | Path = "."
                         ) -> dict[str, tuple[RequestRecord, ...]]:
    """Train/validation only; a held_out declaration is never opened.

    The established three-split API above remains unchanged. Learning manifests
    require inline requests so redirects cannot bypass quarantine. Metadata is
    retained as supplied, never converted to feasibility targets. Repeated
    families within one split are permitted; near families across splits are not.
    """
    if set(paths) not in ({"train", "validation"}, {"train", "validation", "held_out"}):
        raise ValueError("Provide train/validation with only optional held_out declaration")
    resolved = {name: guard_learning_path(Path(base_dir) / paths[name])
                for name in ("train", "validation")}
    if resolved["train"] == resolved["validation"]:
        raise ValueError("Learning split paths must be distinct")
    if "held_out" in paths:
        held = (Path(base_dir) / paths["held_out"]).resolve()
        if held in resolved.values():
            raise ValueError("Learning path aliases held_out")
    splits, ids, canonical, families = {}, set(), set(), {}
    benchmarks = {course_family(PlanningInput.from_request(raw)) for _, raw in BENCHMARKS}
    for name, path in resolved.items():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        _guard_learning_payload(payload)
        entries = payload.get("requests") if isinstance(payload, dict) else payload
        if not isinstance(entries, list) or not entries:
            raise ValueError("Each learning split requires inline request rows")
        if any(not isinstance(row, dict) or "request_file" in row for row in entries):
            raise ValueError("Learning manifests require inline requests; request_file redirects forbidden")
        records = load_manifest(path)
        families[name] = set()
        for record in records:
            key = canonical_request(record.request)
            if record.identity in ids or key in canonical:
                raise ValueError(f"Duplicate learning identity/request: {record.identity}")
            ids.add(record.identity)
            canonical.add(key)
            family = course_family(record.request)
            if any(near_family(family, benchmark) for benchmark in benchmarks):
                raise ValueError(f"Benchmark family or near-duplicate excluded: {record.identity}")
            families[name].add(family)
        splits[name] = records
    if any(near_family(a, b) for a in families["train"] for b in families["validation"]):
        raise ValueError("Train/validation course families overlap or are near-duplicates")
    return splits
