"""Course data for the solver, read from Supabase.

Supabase splits the data into three tables (courses, sections, meetings) and
stores prerequisites as text only. `build_courses` turns those rows into the
exact shape csp_solver.load_courses returns from the JSON files, so the solver,
the API and the evaluation don't change.

Prerequisite checklists (option A): Supabase has no all/any checklists, so we
attach saved ones from course_data/parsed/:
  prereqs_verified.json  checklists from the original course data (trusted)
  prereqs_llm.json       checklists from the LLM converter (used with a warning)
A saved checklist is attached only if its courses are exactly the courses
named in Supabase's current text, so a changed catalog rule is never checked
against an old checklist. If Supabase has no text, the saved checklist is used
and the course is flagged.
"""

import json
import os
from pathlib import Path

from csp_solver import normalize_course_id

PARSED_DIR = Path(__file__).resolve().parent.parent / "course_data" / "parsed"
VERIFIED_FILE = PARSED_DIR / "prereqs_verified.json"
LLM_FILE = PARSED_DIR / "prereqs_llm.json"

# Section names end in a component code: "1R08-REC", "01-LEC".
COMPONENT_TYPES = {
    "LEC": "lecture", "REC": "recitation", "LAB": "laboratory", "SEM": "seminar",
    "IND": "independent_study", "RSC": "research", "INT": "internship",
}


# ---------------------------------------------------------------------------
# Rows -> solver shape (pure, no network: easy to test)

def section_type(section_name):
    code = section_name.rsplit("-", 1)[-1].upper()
    if code not in COMPONENT_TYPES:
        raise ValueError(f"unknown section component '{code}' in '{section_name}'")
    return COMPONENT_TYPES[code]


def hhmm(value):
    """Postgres time '14:30:00' -> '14:30' (None stays None)."""
    return None if value is None else str(value)[:5]


def credits_of(row):
    value = row["credits_min"]
    if value is None:
        return 0
    value = float(value)
    return int(value) if value.is_integer() else value


def text_or_none(value):
    return {"text": value} if value else None


def build_courses(term, course_rows, section_rows, meeting_rows):
    """{course_id: course} for one term, same shape as csp_solver.load_courses."""
    meetings_by_section = {}
    for m in sorted(meeting_rows, key=lambda m: m["meeting_index"]):
        meetings_by_section.setdefault(m["section_id"], []).append(m)

    sections_by_course = {}
    for s in section_rows:
        if s["term_id"] == term:
            sections_by_course.setdefault(normalize_course_id(s["course_id"]), []).append(s)

    courses = {}
    for row in course_rows:
        if row["term_id"] != term:
            continue
        cid = normalize_course_id(row["course_id"])
        sections = []
        for s in sorted(sections_by_course.get(cid, []), key=lambda s: s["section_id"]):
            meetings = meetings_by_section.get(s["section_id"], [])
            kinds = {m["schedule_type"] for m in meetings} or {"unknown"}
            # One unknown meeting makes the whole section's time unknown.
            schedule_type = ("unknown" if "unknown" in kinds else
                             "asynchronous" if kinds == {"asynchronous"} else "scheduled")
            sections.append({
                # "HTR01-1269-5586" -> "5586", the class number students see
                "id": s["section_id"].rsplit("-", 1)[-1],
                "type": section_type(s["section_name"]),
                "schedule_type": schedule_type,
                "meetings": [{"days": list(m["days"]) if m["start_time"] else [],
                              "start": hhmm(m["start_time"]), "end": hhmm(m["end_time"])}
                             for m in meetings] or [{"days": [], "start": None, "end": None}],
            })
        types = {s["type"] for s in sections}
        components = (["lecture"] if "lecture" in types else []) + sorted(types - {"lecture"})
        courses[cid] = {
            "term": term,
            "course_id": cid,
            "credits": credits_of(row),
            "prerequisites": text_or_none(row.get("prerequisites")),
            "corequisites": text_or_none(row.get("corequisites")),
            "required_components": components,
            "sections": sections,
        }
    return courses


# ---------------------------------------------------------------------------
# Option A: attach saved checklists

def _load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def checklist_matches(saved, text):
    """A saved checklist fits Supabase's text if the text is unchanged, or if
    the rule part of the new text names exactly the checklist's courses
    (restrictions like "Not credited if you passed MATH 12400" are ignored)."""
    from app.llm.prereq_parser import clean_text, course_ids_in_text, logic_text, tree_courses
    if saved.get("text") and " ".join(saved["text"].split()) == " ".join(text.split()):
        return True
    named = course_ids_in_text(logic_text(clean_text(text)))
    return {normalize_course_id(c) for c in tree_courses(saved["tree"])} == named


def attach_saved_prereqs(courses, term, verified=None, llm=None):
    """Give courses back their all/any checklists. Returns {course_id: note}
    explaining each one that couldn't be attached (for logs and debugging)."""
    verified = _load(VERIFIED_FILE).get(term, {}) if verified is None else verified
    llm = _load(LLM_FILE).get(term, {}) if llm is None else llm
    skipped = {}
    for cid, course in courses.items():
        text = (course["prerequisites"] or {}).get("text")
        saved_v = verified.get(cid)
        saved_l = llm.get(cid) if (llm.get(cid) or {}).get("status") == "ok" else None

        if saved_v and (text is None or checklist_matches(saved_v, text)):
            course["prerequisites"] = {**saved_v["tree"], "text": text or saved_v["text"]}
            if text is None:
                course["prereq_note"] = "Supabase has no prereq text; used saved checklist"
        elif saved_l and (text is None or checklist_matches(saved_l, text)):
            course["prerequisites"] = {"text": text or saved_l["text"]}
            course["llm_prerequisites"] = saved_l
        elif saved_v or saved_l:
            skipped[cid] = "prereq text changed since the checklist was made; left unverified"
    return skipped


# ---------------------------------------------------------------------------
# Supabase access

def _client():
    from dotenv import load_dotenv
    from supabase import create_client
    load_dotenv()
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])


PAGE_SIZE = 500


def _fetch_all(query):
    """Supabase returns at most ~1000 rows per request, so page through."""
    rows, offset = [], 0
    while True:
        batch = query.range(offset, offset + PAGE_SIZE - 1).execute().data
        rows.extend(batch)
        if len(batch) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE


IN_CHUNK = 100   # keep .in_() filters short enough for the request URL


def _fetch_in(make_query, column, values):
    """Rows whose `column` is one of `values`, asked for in chunks."""
    values = sorted(values)
    rows = []
    for i in range(0, len(values), IN_CHUNK):
        rows.extend(_fetch_all(make_query().in_(column, values[i:i + IN_CHUNK])))
    return rows


def load_from_supabase(term, course_ids=None, client=None):
    """Courses for one term in the solver's shape.

    course_ids: only fetch these courses (the ones in the student's request).
    None fetches the whole term (used by the evaluation script).
    """
    client = client or _client()

    def courses_q():
        return client.table("courses").select("*").eq("term_id", term).order("course_id")

    def sections_q():
        return client.table("sections").select("*").eq("term_id", term).order("section_id")

    if course_ids is None:
        course_rows = _fetch_all(courses_q())
        section_rows = _fetch_all(sections_q())
    else:
        ids = {normalize_course_id(c) for c in course_ids}
        course_rows = _fetch_in(courses_q, "course_id", ids)
        section_rows = _fetch_in(sections_q, "course_id", ids)

    # Only the meetings of the sections we fetched (not the whole table).
    meeting_rows = _fetch_in(
        lambda: client.table("meetings").select("*").order("section_id").order("meeting_index"),
        "section_id", {s["section_id"] for s in section_rows})
    courses = build_courses(term, course_rows, section_rows, meeting_rows)
    skipped = attach_saved_prereqs(courses, term)
    if skipped:
        print(f"{len(skipped)} saved prereq checklists no longer match Supabase: "
              f"{sorted(skipped)}")
    return courses


def terms_in_supabase(client=None):
    client = client or _client()
    return {row["term_id"] for row in client.table("terms").select("term_id").execute().data}
