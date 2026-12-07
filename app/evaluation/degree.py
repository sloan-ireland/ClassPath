from __future__ import annotations

from collections.abc import Mapping
import re

from app import major_requirements as major

from ._common import course_id, course_map, course_set, issue, number, record, status
from .validator import validate_schedule


def _eligible(cid: str) -> bool:
    match = re.fullmatch(r"([A-Z]+) (\d+)[A-Z]*", cid)
    return bool(match and match[1] == major.ELECTIVE_SUBJECT
                and int(match[2]) > major.ELECTIVE_NUMBER_EXCLUSIVE
                and cid not in major.ELECTIVE_EXCLUSIONS
                and cid not in major.REQUIRED_COURSES)


def _summary(courses: set[str], credits: dict, phase: str, issues: list) -> dict:
    required = set(major.REQUIRED_COURSES)
    missing = sorted(required - courses)
    eligible = {cid for cid in courses if _eligible(cid)}
    unknown_credits = sorted(cid for cid in courses if credits.get(cid) is None)
    cap_groups = []
    grouped = set()
    known_elective = 0.0
    uncertain_elective = False
    for members, cap in major.ELECTIVE_CAPS:
        taken = sorted(eligible & members)
        grouped.update(members)
        known = sum(credits[c] for c in taken if credits.get(c) is not None)
        counted = min(known, cap)
        unknown = [c for c in taken if credits.get(c) is None]
        uncertain = bool(unknown) and counted < cap
        uncertain_elective |= uncertain
        known_elective += counted
        cap_groups.append({"courses": sorted(members), "selected_courses": taken,
                           "cap": cap, "known_raw_credits": known,
                           "counted_credits_lower_bound": counted,
                           "counted_credits": None if uncertain else counted,
                           "unknown_credit_courses": unknown,
                           "excluded_known_credits": max(0.0, known - cap)})
    ungrouped = eligible - grouped
    known_elective += sum(credits[c] for c in ungrouped if credits.get(c) is not None)
    uncertain_elective |= any(credits.get(c) is None for c in ungrouped)
    elective_remaining = max(0.0, major.ELECTIVE_CREDITS - known_elective)
    if missing:
        issue(issues, "degree_required_courses_missing", "Local major checklist still has required courses missing.",
              "info", phase=phase, courses=missing)
    if elective_remaining and not uncertain_elective:
        issue(issues, "degree_elective_shortfall", "Countable elective credits are below the local checklist requirement.",
              "info", phase=phase, remaining_credits=elective_remaining)
    elif elective_remaining:
        issue(issues, "unknown_degree_electives", "Missing credit evidence prevents determining the elective shortfall.",
              "unknown", phase=phase)
    checklist_status = ("incomplete" if missing or elective_remaining and not uncertain_elective
                        else "indeterminate" if elective_remaining else "complete")
    total = sum(v for c, v in credits.items() if c in courses and v is not None)
    return {
        "status": checklist_status,
        "courses": sorted(courses),
        "required": {"completed" if phase == "earned" else "covered": sorted(required & courses),
                     "missing": missing,
                     "expected_checklist_credits": sum(major.REQUIRED_COURSES.values())},
        "credits": {"known_total": total, "total": None if unknown_credits else total,
                    "unknown_courses": unknown_credits},
        "electives": {"required_credits": major.ELECTIVE_CREDITS,
                      "eligible_courses": sorted(eligible),
                      "excluded_courses": sorted(courses - eligible),
                      "counted_credits_lower_bound": known_elective,
                      "counted_credits": None if uncertain_elective else known_elective,
                      "requirement_met": True if not elective_remaining else None if uncertain_elective else False,
                      "remaining_credits": None if elective_remaining and uncertain_elective else elective_remaining,
                      "cap_groups": cap_groups},
    }


def evaluate_degree_progress(request, schedule=None, catalog=None) -> dict:
    """JSON-safe local checklist, with earned evidence and conditional projection.

    completed is passed-course evidence; completed_credits alone supplies earned
    credits. Catalog nominal credits are used only for newly projected courses.
    The top status describes earned progress/evidence, plus schedule violations;
    projected progress never awards earned credit or asserts a pending pass.
    """
    issues = []
    req = record(request)
    if req is None:
        issue(issues, "malformed_request", "Request must follow the planning contract.")
        req = {}
    completed = course_set(req.get("completed", ()), issues, "completed")
    actual = course_map(req.get("completed_credits", {}), issues, "completed_credits")
    grades = course_map(req.get("completed_grades", {}), issues, "completed_grades")
    earned_credits = {}
    for cid in sorted(completed):
        grade = grades.get(cid)
        if isinstance(grade, str) and grade.strip().upper() in {"F", "W", "WU", "WF", "INC", "I", "IP"}:
            issue(issues, "contradictory_completion_evidence", "Completed means passed, but supplied grade does not establish a pass.", course_id=cid)
            continue
        credit = number(actual.get(cid))
        if credit is None:
            issue(issues, "unknown_earned_credits", "Actual earned-credit evidence is missing or unusable; nominal/checklist credits are not earned evidence.",
                  "unknown", course_id=cid, phase="earned")
        earned_credits[cid] = credit
    completed = set(earned_credits)
    earned = _summary(completed, earned_credits, "earned", issues)
    projected, validation = None, None
    if schedule is not None:
        plan = record(schedule)
        planned = set()
        selections = plan.get("selections") if plan else None
        if not isinstance(selections, (list, tuple)):
            issue(issues, "unknown_projected_schedule", "Projected schedule has no usable selections.", "unknown", phase="projected")
            selections = []
        for selection in selections:
            selection = record(selection)
            cid = course_id(selection.get("course_id")) if selection else None
            if cid is None:
                issue(issues, "invalid_projected_selection", "Projected selection has no course identity.", phase="projected")
            elif cid in planned:
                issue(issues, "duplicate_projected_course", "Duplicate projected courses count once.", phase="projected", course_id=cid)
            else:
                planned.add(cid)
        projected_credits = dict(earned_credits)
        if catalog is not None:
            normalized = course_map(catalog, issues, "catalog")
            validation = validate_schedule(catalog, req, schedule)
            for finding in validation["issues"]:
                issues.append({**finding, "phase": "projected_schedule"})
        else:
            normalized = {}
            issue(issues, "unknown_projection_catalog", "No catalog supplied to verify planned credits, sections, or academic eligibility.", "unknown", phase="projected")
        for cid in sorted(planned - completed):
            course = record(normalized.get(cid))
            credit = number(course.get("credits")) if course else None
            projected_credits[cid] = credit
            if credit is None:
                issue(issues, "unknown_projected_credits", "Planned course credits are unconfirmed.", "unknown", course_id=cid, phase="projected")
        projected = _summary(completed | planned, projected_credits, "projected", issues)
        projected.update({"conditional_on_passing": True,
                          "new_courses": sorted(planned - completed),
                          "already_earned_courses": sorted(planned & completed),
                          "schedule_status": validation["status"] if validation else "indeterminate",
                          "credits_source": "actual earned evidence plus catalog nominal credits for new courses"})
    evidence_status = status(issues)
    overall = ("invalid" if evidence_status == "invalid" else "incomplete" if earned["status"] == "incomplete"
               else "indeterminate" if evidence_status == "indeterminate" else earned["status"])
    return {"status": overall, "evidence_status": evidence_status, "checklist_status": major.CHECKLIST_STATUS,
            "earned": earned, "projected": projected, "schedule_validation": validation,
            "issues": issues,
            "limitations": [
                "User-confirmed local major-only checklist; not institution-certified graduation eligibility.",
                "Missing actual earned credits remain unknown even when nominal catalog/checklist credits exist.",
                "Projected checklist coverage is conditional on passing; pending courses do not become earned courses.",
                "No institutional grade, residency, transfer, repeat-credit, or waiver policies are invented.",
            ]}
