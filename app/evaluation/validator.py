from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import date, timedelta
import re

from ._common import course_id, course_map, course_set, issue, number, record, status
from .rules import evaluate_rule

RULE_FIELDS = ("prerequisites", "corequisites", "pre_or_corequisites")
_MISSING_RULE = object()
DAY_INDEX = {day: n for n, day in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))}
LIMITATIONS = [
    "Dataset experiment ignores registration pairings/cohort links. Component coverage does not verify registration links; only supplied link evidence is enforced.",
    "Undated meetings use the dataset assumption of overlapping regular-session dates.",
    "No seats, institutional waivers, transfer equivalencies, or official registration certification are inferred.",
]


def _term(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"20\d{2}-(spring|summer|fall|winter)", value))


def _time(value) -> int | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{2}:\d{2}", value):
        return None
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute if 0 <= hour < 24 and 0 <= minute < 60 else None


def _dates(meeting: dict, section: dict, course: dict, issues: list, context: dict):
    bounds = []
    for key in ("start_date", "end_date"):
        value = next((obj[key] for obj in (meeting, section, course) if key in obj), None)
        if value is None:
            bounds.append(None)
        else:
            try:
                bounds.append(date.fromisoformat(value))
            except (TypeError, ValueError):
                issue(issues, "unknown_meeting_dates", "Meeting date cannot be interpreted.", "unknown", **context)
                bounds.append(None)
    if all(bounds) and bounds[0] > bounds[1]:
        issue(issues, "invalid_meeting_dates", "Meeting starts after its end date.", **context)
        return (None, None)
    return tuple(bounds)


def _meetings(course: dict, section: dict, issues: list, context: dict) -> list:
    schedule_type = section.get("schedule_type")
    if schedule_type == "asynchronous":
        # Explicit async evidence, not empty/unknown times, removes time conflicts.
        async_meetings = section.get("meetings", [])
        if not isinstance(async_meetings, list) or any(
                not isinstance(m, Mapping) or not {"days", "start", "end"} <= m.keys()
                or not isinstance(m["days"], list)
                or any(not isinstance(d, str) or d not in DAY_INDEX for d in m["days"])
                for m in async_meetings):
            issue(issues, "unknown_meeting_time", "Asynchronous meeting container or records are malformed.", "unknown", **context)
            return []
        if async_meetings:
            nonempty = any(any(m.get(k) for k in ("days", "start", "end")) for m in async_meetings)
            if nonempty:
                issue(issues, "inconsistent_asynchronous_schedule", "Asynchronous section also has timed meetings.", "unknown", **context)
            else:
                return []
        else:
            return []
    elif schedule_type != "scheduled":
        issue(issues, "unknown_schedule", "Section meeting schedule is unknown or unsupported.", "unknown", **context)
    meetings = section.get("meetings")
    if not isinstance(meetings, list) or not meetings:
        issue(issues, "unknown_meeting_time", "No confirmed timed meetings are supplied.", "unknown", **context)
        return []
    result = []
    for meeting in meetings:
        if not isinstance(meeting, Mapping):
            issue(issues, "unknown_meeting_time", "Malformed meeting record.", "unknown", **context)
            continue
        days, start, end = meeting.get("days"), _time(meeting.get("start")), _time(meeting.get("end"))
        if not isinstance(days, list) or not days or any(not isinstance(d, str) or d not in DAY_INDEX for d in days) or start is None or end is None:
            issue(issues, "unknown_meeting_time", "Meeting days/start/end are unconfirmed.", "unknown", **context)
            continue
        if end <= start:
            issue(issues, "invalid_meeting_time", "Meeting end must follow its start within the same day.", **context)
            continue
        start_date, end_date = _dates(meeting, section, course, issues, context)
        result.append({**context, "days": set(days), "start": start, "end": end,
                       "start_date": start_date, "end_date": end_date})
    return result


def _overlap(left: dict, right: dict) -> bool:
    days = left["days"] & right["days"]
    if not days or left["start"] >= right["end"] or right["start"] >= left["end"]:
        return False
    lower = max((d for d in (left["start_date"], right["start_date"]) if d), default=None)
    upper = min((d for d in (left["end_date"], right["end_date"]) if d), default=None)
    if lower and upper:
        if lower > upper:
            return False
        return any(lower + timedelta(days=(DAY_INDEX[d] - lower.weekday()) % 7) <= upper for d in days)
    return True


def _links(course: dict, sections: list[dict], chosen: set[str], issues: list, cid: str):
    """Enforce only explicit, documented link evidence; never invent pairings."""
    evidence = False
    if "allowed_section_combinations" in course:
        evidence = True
        combinations = course["allowed_section_combinations"]
        if not isinstance(combinations, list) or any(
                not isinstance(c, (list, tuple)) or any(not isinstance(s, (str, int)) for s in c)
                for c in combinations):
            issue(issues, "unknown_registration_links", "Malformed allowed section combinations.", "unknown", course_id=cid)
        elif chosen not in [{str(s) for s in c} for c in combinations]:
            issue(issues, "registration_link_violation", "Selection is not an explicitly allowed section combination.", course_id=cid)
    for section in sections:
        if "linked_section_ids" in section:
            evidence = True
            links = section["linked_section_ids"]
            if not isinstance(links, list) or any(not isinstance(s, (str, int)) for s in links):
                issue(issues, "unknown_registration_links", "Malformed linked-section evidence.", "unknown", course_id=cid, section_id=str(section["id"]))
            elif not {str(s) for s in links} <= chosen:
                issue(issues, "registration_link_violation", "An explicitly required linked section is missing.", course_id=cid, section_id=str(section["id"]))
        for field in ("registration_restrictions", "cohort_restrictions"):
            if section.get(field):
                evidence = True
                issue(issues, "unknown_registration_restriction", "Supplied registration restriction requires evidence beyond section coverage.", "unknown", course_id=cid, field=field)
    for field in ("registration_restrictions", "cohort_restrictions"):
        if course.get(field):
            evidence = True
            issue(issues, "unknown_registration_restriction", "Supplied registration restriction requires evidence beyond section coverage.", "unknown", course_id=cid, field=field)
    return evidence


def _check_rules(course, sections, overrides, completed, selected, grades, issues, cid):
    for field in RULE_FIELDS:
        base = overrides.get(field, course.get(field, _MISSING_RULE))
        # Missing required rule fields remain unknown. Explicit null corequisites
        # mean no requirement; null in other rule fields remains unknown.
        # The absent optional combined field adds no new assertion.
        if field == "pre_or_corequisites" and field not in course and field not in overrides and not any(
                field in s or field in (s.get("academic_rules") or {}) for s in sections):
            continue
        rules = []
        for section in sections:
            section_rules = section.get("academic_rules", {})
            if not isinstance(section_rules, Mapping):
                issue(issues, "unknown_section_rules", "Section academic overrides are malformed.", "unknown", course_id=cid, section_id=str(section["id"]))
                section_rules = {}
            rule = section_rules.get(field, section.get(field, base))
            if not any(rule == prior for prior in rules):
                rules.append(rule)
        if not sections:
            rules = [base]
        available = completed if field == "prerequisites" else completed | (selected - {cid})
        # Selected courses have no earned grades. Stale grades for non-completed
        # courses never act as evidence of a future passing grade.
        prior_grades = {c: g for c, g in grades.items() if c in completed}
        for rule in rules:
            if field == "corequisites" and rule is None:
                continue
            result = evaluate_rule(rule, available, prior_grades)
            if result.value is False:
                issue(issues, "academic_rule_not_met", f"{field} not met.", course_id=cid, field=field, reasons=result.reasons)
            if result.value is None or result.unknowns:
                issue(issues, "unknown_academic_rule", f"{field} cannot be fully verified.", "unknown", course_id=cid, field=field, reasons=result.unknowns)


def validate_schedule(catalog, request, schedule, partial=False) -> dict:
    """Return a JSON-safe dict. Errors dominate unknowns; warnings are advisory.

    Inputs are app.planning objects or their plain dict representations. Partial
    validation waives only minimum credits and absent semester-required courses.
    """
    issues = []
    req, plan = record(request), record(schedule)
    result = {"status": "indeterminate", "issues": issues, "partial": bool(partial),
              "credits": {"known_total": 0.0, "total": None, "unknown_courses": []},
              "registration_links": {"evidence_courses": [], "unverified_courses": []},
              "limitations": list(LIMITATIONS)}
    if req is None:
        issue(issues, "malformed_request", "Request must follow the planning contract.")
        req = {}
    requested_term = req.get("term")
    if not _term(requested_term):
        issue(issues, "invalid_request_term", "Request term must use YYYY-season.")
    completed = course_set(req.get("completed", ()), issues, "completed")
    required = course_set(req.get("required", ()), issues, "required")
    course_set(req.get("optional", ()), issues, "optional")
    grades = course_map(req.get("completed_grades", {}), issues, "completed_grades")
    overrides = course_map(req.get("academic_rules", {}), issues, "academic_rules")
    minimum, maximum = number(req.get("min_credits", 0)), number(req.get("max_credits", 18))
    if minimum is None or maximum is None or minimum > maximum:
        issue(issues, "invalid_credit_bounds", "Require finite 0 <= minimum <= maximum credits.")
    if plan is None:
        issue(issues, "unknown_schedule", "No schedule evidence supplied.", "unknown")
        result["status"] = status(issues)
        return result
    if not _term(plan.get("term")):
        issue(issues, "invalid_schedule_term", "Schedule term must use YYYY-season.")
    elif plan["term"] != requested_term:
        issue(issues, "term_mismatch", "Schedule term differs from request term.")
    if not isinstance(catalog, Mapping):
        issue(issues, "unknown_catalog", "Catalog must be a course-keyed mapping.", "unknown")
        catalog = {}
        catalog_unknown = True
    else:
        catalog_unknown = False
    normalized_catalog = course_map(catalog, issues, "catalog")
    selections = plan.get("selections")
    if not isinstance(selections, (list, tuple)):
        issue(issues, "malformed_selections", "Schedule selections must be a sequence.")
        selections = []
    parsed = []
    selected = set()
    for selection in selections:
        selection = record(selection)
        cid = course_id(selection.get("course_id")) if selection else None
        if cid is None:
            issue(issues, "invalid_selection", "Selection needs a canonical course identity.")
            continue
        if cid in selected:
            issue(issues, "duplicate_course", "Course appears more than once; credits count once.", course_id=cid)
        selected.add(cid)
        parsed.append((cid, selection))
    all_meetings, seen_sections, credited = [], set(), set()
    unknown_credits = set()
    for cid, selection in parsed:
        course = record(normalized_catalog.get(cid))
        if course is None:
            issue(issues, "course_not_offered" if not catalog_unknown else "unknown_course",
                  "Selected course is absent from the supplied catalog.", "unknown" if catalog_unknown else "error", course_id=cid)
            unknown_credits.add(cid)
            continue
        if course_id(course.get("course_id")) != cid:
            issue(issues, "catalog_identity_mismatch", "Catalog key and course identity differ.", course_id=cid)
        if course.get("term") is None:
            issue(issues, "unknown_catalog_term", "Catalog course term is not confirmed.", "unknown", course_id=cid)
        elif course["term"] != requested_term:
            issue(issues, "catalog_term_mismatch", "Selected course belongs to a different term.", course_id=cid)
        if course.get("offered") is False:
            issue(issues, "course_not_offered", "Course is explicitly not offered.", course_id=cid)
        if cid not in credited:
            credits = number(course.get("credits"))
            if credits is None:
                unknown_credits.add(cid)
                issue(issues, "unknown_course_credits", "Catalog credits are unconfirmed.", "unknown", course_id=cid)
            else:
                result["credits"]["known_total"] += credits
            credited.add(cid)
        raw_sections = course.get("sections")
        section_lookup = {}
        if not isinstance(raw_sections, list):
            issue(issues, "unknown_sections", "Course section offerings are unconfirmed.", "unknown", course_id=cid)
            raw_sections = []
        elif not raw_sections:
            issue(issues, "course_not_offered", "Course has no offered sections.", course_id=cid)
        for section in raw_sections:
            if not isinstance(section, Mapping) or not isinstance(section.get("id"), (str, int)):
                issue(issues, "malformed_catalog_section", "Catalog section identity is malformed.", "unknown", course_id=cid)
                continue
            sid = str(section["id"])
            if sid in section_lookup:
                issue(issues, "ambiguous_section_identity", "Catalog repeats a section identity.", course_id=cid, section_id=sid)
            section_lookup[sid] = section
        ids = selection.get("section_ids")
        if not isinstance(ids, (list, tuple)) or any(not isinstance(s, (str, int)) for s in ids):
            issue(issues, "malformed_section_ids", "Selection must provide a sequence of section IDs.", course_id=cid)
            ids = []
        chosen_sections = []
        for value in ids:
            sid = str(value)
            if sid in seen_sections:
                issue(issues, "duplicate_section", "Section is selected more than once.", course_id=cid, section_id=sid)
                continue
            seen_sections.add(sid)
            section = section_lookup.get(sid)
            if section is None:
                issue(issues, "section_not_offered", "Section does not belong to this course offering.", course_id=cid, section_id=sid)
                continue
            context = {"course_id": cid, "section_id": sid}
            if "course_id" in section and course_id(section["course_id"]) != cid:
                issue(issues, "section_identity_mismatch", "Section identifies a different course.", **context)
            if section.get("term", course.get("term")) != requested_term:
                issue(issues, "section_term_mismatch", "Section term differs from the request term.", **context)
            if section.get("offered") is False:
                issue(issues, "section_not_offered", "Section is explicitly not offered.", **context)
            chosen_sections.append(section)
            all_meetings.extend(_meetings(course, section, issues, context))
        components = course.get("required_components")
        if not isinstance(components, list) or not components or any(not isinstance(c, str) or not c for c in components):
            issue(issues, "unknown_required_components", "Exact required course components are unconfirmed.", "unknown", course_id=cid)
        else:
            expected = Counter(c.lower() for c in components)
            actual = Counter(str(s.get("type", "")).lower() for s in chosen_sections)
            if any(v != 1 for v in expected.values()):
                issue(issues, "unknown_required_components", "Component specification is ambiguous.", "unknown", course_id=cid)
            if actual != expected:
                issue(issues, "component_mismatch", "Select exactly one section of each required component, with no extras.", course_id=cid, expected=dict(expected), actual=dict(actual))
        explicit_links = _links(course, chosen_sections, {str(s) for s in ids}, issues, cid)
        bucket = "evidence_courses" if explicit_links else "unverified_courses"
        if cid not in result["registration_links"][bucket]:
            result["registration_links"][bucket].append(cid)
        override = overrides.get(cid, {})
        if not isinstance(override, Mapping):
            issue(issues, "unknown_academic_override", "Course academic override is malformed.", "unknown", course_id=cid)
            override = {}
        _check_rules(course, chosen_sections, override, completed, selected, grades, issues, cid)
    for n, left in enumerate(all_meetings):
        for right in all_meetings[n + 1:]:
            if _overlap(left, right):
                issue(issues, "time_conflict", "Selected meetings overlap on a shared day and date.",
                      course_id=left["course_id"], section_id=left["section_id"],
                      other_course_id=right["course_id"], other_section_id=right["section_id"])
    if not partial:
        for cid in sorted(required - selected):
            issue(issues, "required_course_missing", "Required semester course is not selected.", course_id=cid)
    known_total = result["credits"]["known_total"]
    result["credits"]["unknown_courses"] = sorted(unknown_credits)
    result["credits"]["total"] = None if unknown_credits else known_total
    if maximum is not None and known_total > maximum:
        issue(issues, "maximum_credits_exceeded", "Known credits exceed the requested maximum.")
    elif maximum is not None and unknown_credits:
        issue(issues, "unknown_credit_limit", "Unknown credits prevent verifying the maximum.", "unknown")
    if not partial and minimum is not None and known_total < minimum:
        if unknown_credits:
            issue(issues, "unknown_credit_minimum", "Unknown credits prevent verifying the minimum.", "unknown")
        else:
            issue(issues, "minimum_credits_not_met", "Schedule is below the requested minimum credits.")
    result["status"] = status(issues)
    return result
