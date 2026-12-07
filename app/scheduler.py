"""Step 3 of /schedule: turn a PlanningRequest (from the LLM step) into
ranked schedules using the CSP + heuristic search solver.

Course data comes from Supabase (app/course_source.py), converted to the
same shape the solver used with the JSON files. Set COURSE_SOURCE=json to use
course_data/*.json instead; the tests do this so they run without network or
Supabase keys. If Supabase can't be reached, we fall back to the JSON files
and say so in the report.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from app.schemas import PlanningRequest
from csp_solver import load_courses, normalize_course_id, solve

DATA_DIR = Path(__file__).resolve().parent.parent / "course_data"

# Which data each term actually came from ("supabase" or "json"), for the report.
data_source: dict[str, str] = {}


def _source() -> str:
    return os.getenv("COURSE_SOURCE", "supabase").lower()


@lru_cache(maxsize=128)
def get_courses(term: str, course_ids: frozenset[str] | None = None) -> dict:
    """Courses for one term. With course_ids, only those courses are fetched
    (the ones the LLM step put in the request); None loads the whole term.
    Results are cached, so a repeated request doesn't hit Supabase again."""
    if _source() == "supabase":
        try:
            from app.course_source import load_from_supabase
            courses = load_from_supabase(term, course_ids=course_ids)
            data_source[term] = "supabase"
            return courses
        except Exception as error:
            print(f"Supabase unavailable ({error}); using course_data/*.json")
    data_source[term] = "json"
    courses = load_courses(term, data_dir=str(DATA_DIR))
    if course_ids is not None:
        courses = {cid: c for cid, c in courses.items() if cid in course_ids}
    return courses


@lru_cache(maxsize=None)
def available_terms() -> frozenset[str]:
    if _source() == "supabase":
        try:
            from app.course_source import terms_in_supabase
            return frozenset(terms_in_supabase())
        except Exception as error:
            print(f"Supabase unavailable ({error}); using course_data/*.json")
    return frozenset(json.loads(p.read_text())["term"] for p in DATA_DIR.glob("*.json"))


def build_schedules(request: PlanningRequest, top_k: int = 3) -> dict:
    """Run the CSP solver on an extracted PlanningRequest.

    Returns {"schedules": [...], "report": {...}} where report explains
    blocked courses (missing prereqs, not offered) and unverified prereqs.
    """
    if request.term not in available_terms():
        raise ValueError(
            f"No course data for term '{request.term}'. "
            f"Available: {sorted(available_terms())}"
        )

    # Only pass preferences the student actually stated; the solver's
    # DEFAULT_PREFS fill in everything else.
    prefs = {k: v for k, v in request.prefs.model_dump().items()
             if v not in (None, [])}

    # Fetch sections only for the courses the student asked about.
    # (Completed courses are only used for prereq checks, so no sections needed.)
    wanted = frozenset(normalize_course_id(c)
                       for c in request.required + request.optional)

    schedules, report = solve(
        get_courses(request.term, wanted),
        required=request.required,
        optional=request.optional,
        completed=request.completed,
        min_credits=request.min_credits,
        max_credits=request.max_credits,
        prefs=prefs,
        top_k=top_k,
    )
    report["data_source"] = data_source.get(request.term)
    return {"schedules": schedules, "report": report}
