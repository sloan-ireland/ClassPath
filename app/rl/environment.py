from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import math
from numbers import Integral, Real
import random
import re
from typing import Any, Mapping

from app.major_requirements import (
    ELECTIVE_CAPS, ELECTIVE_CREDITS, ELECTIVE_EXCLUSIONS,
    ELECTIVE_NUMBER_EXCLUSIVE, ELECTIVE_SUBJECT, REQUIRED_COURSES,
)
from app.planning import CourseSelection, PlanningInput, Schedule, normalize_course_id
from .rewards import normalize_preference_weights, score_preferences
from .rules import evaluate_rule


@dataclass(frozen=True)
class SchedulingAction:
    """Stable action descriptor; course_id=None and section_ids=() denotes STOP."""
    course_id: str | None
    section_ids: tuple[str, ...] = ()

    @property
    def is_stop(self) -> bool:
        return self.course_id is None


@dataclass(frozen=True)
class _Candidate:
    credits: float
    meetings: tuple[tuple[str, int, int], ...]
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]


_DAYS = frozenset(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))


def _minutes(value: Any) -> int | None:
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        return None
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


def _credit(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _overlap(a: tuple[str, int, int], b: tuple[str, int, int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _unsupported_evidence(record: dict, *, section: bool = False) -> list[str]:
    """Fail closed on supplied evidence whose schema this prototype cannot use."""
    reasons = []
    for key in record:
        name = str(key).lower()
        if any(word in name for word in ("link", "pairing", "registration")):
            reasons.append(f"unsupported registration-link evidence: {key}")
        elif name in {"academic_rules", "academic_overrides", "section_rules", "section_academic_rules", "restrictions"} or (
            section and name in {"prerequisites", "corequisites", "pre_or_corequisites"}
            and key != "prerequisites"
        ):
            reasons.append(f"unsupported {'section ' if section else ''}academic evidence: {key}")
    return reasons


def _section_times(section: dict) -> tuple[list[tuple[str, int, int]], list[str]]:
    meetings = section.get("meetings")
    if section.get("schedule_type") == "asynchronous":
        if meetings is None or meetings == []:
            return [], []
        if isinstance(meetings, list) and all(
            isinstance(m, dict) and not m.get("days") and m.get("start") is None and m.get("end") is None
            for m in meetings
        ):
            return [], []
        return [], ["asynchronous section has contradictory meeting times"]
    if section.get("schedule_type") != "scheduled" or not isinstance(meetings, list) or not meetings:
        return [], ["unknown meeting times"]
    slots = []
    for meeting in meetings:
        if not isinstance(meeting, dict):
            return [], ["unknown or malformed meeting times"]
        days = meeting.get("days")
        start, end = _minutes(meeting.get("start")), _minutes(meeting.get("end"))
        if (not isinstance(days, list) or not days or not all(isinstance(d, str) and d in _DAYS for d in days)
                or len(set(days)) != len(days) or start is None or end is None or start >= end):
            return [], ["unknown or malformed meeting times"]
        slots.extend((day, start, end) for day in days)
    return slots, []


class SchedulingEnv:
    """Independent RL prototype using the shared PlanningInput/Schedule contract.

    Actions contain exactly one section of each required component, sorted by
    course, component, and section ID; STOP is always the last action. Impossible
    or unsafe combinations remain inspectable but masked. No registration-link
    verification is inferred from component coverage.

    A rejected step returns reward -1 and fresh information without changing the
    episode, including its score and random generator. STOP is masked until the
    required courses and minimum credits are met. With no feasible course action,
    an unmet request can STOP only as an explicitly failed terminal dead end.
    Unknown rules can be explicitly admitted with warnings. Known violations,
    unknown times, and unsatisfied corequisites are always blocked. Corequisites
    may be selected earlier; circular or future-only bundles are safely blocked.
    """

    def __init__(self, catalog: Mapping[str, dict], request: PlanningInput | Any, *,
                 preference_weights: dict | None = None):
        self.preference_weights = normalize_preference_weights(preference_weights)
        self.request = deepcopy(request if isinstance(request, PlanningInput) else PlanningInput.from_request(request))
        self.catalog: dict[str, dict] = {}
        for raw_id, record in catalog.items():
            cid = normalize_course_id(raw_id)
            if cid in self.catalog:
                raise ValueError(f"Duplicate canonical catalog course: {cid}")
            self.catalog[cid] = deepcopy(record)
        self._rng = random.Random()
        actions: list[SchedulingAction] = []
        candidates: list[_Candidate] = []
        self._unavailable: dict[str, str] = {}
        requested = set(self.request.required) | set(self.request.optional)
        for cid in sorted(requested):
            if cid not in self.catalog:
                self._unavailable[cid] = "requested course missing from catalog"
                continue
            record = self.catalog[cid]
            if not isinstance(record, dict):
                self._unavailable[cid] = "malformed course record"
                continue
            components = record.get("required_components")
            sections = record.get("sections")
            if (not isinstance(components, list) or not components
                    or not all(isinstance(c, str) and c for c in components)
                    or len(set(components)) != len(components) or not isinstance(sections, list)):
                self._unavailable[cid] = "unknown or malformed required component coverage"
                continue
            groups = []
            for component in sorted(components):
                options = [s for s in sections if isinstance(s, dict)
                           and s.get("type") == component and s.get("id") is not None]
                groups.append(sorted(options, key=lambda s: str(s["id"])))
            if any(not group for group in groups):
                self._unavailable[cid] = "missing sections for a required component"
                continue
            ids = [str(s["id"]) for s in sections if isinstance(s, dict) and s.get("id") is not None]
            duplicate_ids = len(ids) != len(set(ids))
            for sections_chosen in product(*groups):
                action = SchedulingAction(cid, tuple(str(s["id"]) for s in sections_chosen))
                actions.append(action)
                candidates.append(self._candidate(cid, record, sections_chosen, duplicate_ids))
        self.stop_action = len(actions)
        self.actions = tuple(actions + [SchedulingAction(None)])
        self._candidates = tuple(candidates)
        self.reset()

    def _candidate(self, cid: str, record: dict, sections: tuple[dict, ...], duplicate_ids: bool) -> _Candidate:
        reasons: list[str] = []
        warnings: list[str] = []
        reasons.extend(_unsupported_evidence(record))
        if record.get("term") != self.request.term:
            reasons.append("course not offered in requested term or term unknown")
        try:
            if normalize_course_id(record.get("course_id", cid)) != cid:
                reasons.append("catalog course identity mismatch")
        except (ValueError, TypeError):
            reasons.append("malformed course identity")
        credits = _credit(record.get("credits"))
        if credits is None:
            reasons.append("unknown or invalid course credits")
        if duplicate_ids:
            reasons.append("ambiguous duplicate section IDs")
        slots: list[tuple[str, int, int]] = []
        completed = set(self.request.completed)
        grades = {course: grade for course, grade in self.request.completed_grades.items()
                  if course in completed}
        for section in sections:
            reasons.extend(_unsupported_evidence(section, section=True))
            label = f"{cid} section {section['id']}"
            if "prerequisites" in section:
                evidence = evaluate_rule(section["prerequisites"], completed, grades)
                details = f"{label} prerequisites: " + "; ".join(evidence.reasons)
                if evidence.status is False:
                    reasons.append(details)
                elif evidence.status is None:
                    if self.request.allow_unknown_rules:
                        warnings.append("Unknown academic rule admitted: " + details)
                    else:
                        reasons.append(details)
            if "excluded_completed_courses" in section:
                excluded = section["excluded_completed_courses"]
                try:
                    valid = isinstance(excluded, list) and all(
                        isinstance(course, str) and normalize_course_id(course) == course
                        for course in excluded
                    )
                except (ValueError, TypeError):
                    valid = False
                if not valid:
                    reasons.append(f"{label}: malformed excluded_completed_courses")
                else:
                    conflicts = completed.intersection(excluded)
                    if conflicts:
                        reasons.append(f"{label}: excluded completed courses: " + ", ".join(sorted(conflicts)))
            if section.get("term", record.get("term")) != self.request.term:
                reasons.append("section not offered in requested term")
            section_slots, errors = _section_times(section)
            reasons.extend(errors)
            slots.extend(section_slots)
        if any(_overlap(a, b) for i, a in enumerate(slots) for b in slots[i + 1:]):
            reasons.append("conflict within course components")
        if len(sections) > 1:
            warnings.append(f"{cid}: component coverage verified; registration links unverified")
        return _Candidate(credits or 0.0, tuple(slots), tuple(dict.fromkeys(reasons)), tuple(warnings))

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        if seed is not None:
            self._rng.seed(seed)
        self._selected: list[int] = []
        self._selected_ids: set[str] = set()
        self._slots: list[tuple[str, int, int]] = []
        self._credits = 0.0
        self._score = 0.0
        self._warnings: list[str] = []
        self._terminated = False
        self._truncated = False
        self._failed = False
        self._reward_reason = "reset"
        self._refresh()
        return self._observation(), self._info()

    def _academic(self, cid: str) -> tuple[list[str], list[str]]:
        reasons, warnings = [], []
        record = self.catalog[cid]
        overrides = self.request.academic_rules.get(cid, {})
        if not isinstance(overrides, dict):
            overrides = {}
            malformed_override = True
        else:
            malformed_override = False
        if set(overrides) - {"prerequisites", "corequisites", "pre_or_corequisites"}:
            reasons.append(f"{cid}: unsupported academic override fields")
        fields = {"prerequisites", "corequisites"}
        # An absent optional pre-or-corequisite field means no extra field;
        # an explicitly present null remains unconfirmed.
        if "pre_or_corequisites" in record or "pre_or_corequisites" in overrides:
            fields.add("pre_or_corequisites")
        for field in sorted(fields):
            available = set(self.request.completed)
            if field != "prerequisites":
                available.update(self._selected_ids)
            value = overrides[field] if field in overrides else record.get(field)
            if field == "corequisites" and value is None and (field in overrides or field in record):
                continue
            grades = {course: grade for course, grade in self.request.completed_grades.items()
                      if course in self.request.completed}
            evidence = evaluate_rule(value, available, grades)
            details = f"{cid} {field}: " + "; ".join(evidence.reasons)
            if evidence.status is False:
                reasons.append(details)
            elif evidence.status is None:
                if self.request.allow_unknown_rules:
                    warnings.append("Unknown academic rule admitted: " + details)
                else:
                    reasons.append(details)
        if malformed_override:
            message = f"{cid}: malformed academic override"
            (warnings if self.request.allow_unknown_rules else reasons).append(message)
        return reasons, warnings

    def _refresh(self) -> None:
        self._reasons: list[tuple[str, ...]] = []
        self._action_warnings: list[tuple[str, ...]] = []
        academics = {cid: self._academic(cid) for cid in self.catalog if isinstance(self.catalog[cid], dict)}
        for action, candidate in zip(self.actions, self._candidates):
            reasons = list(candidate.reasons)
            warnings = list(candidate.warnings)
            if self._terminated or self._truncated:
                reasons.append("episode has terminated")
            if action.course_id in self._selected_ids:
                reasons.append("course already selected")
            if action.course_id in self.request.completed:
                reasons.append("course already completed")
            if self._credits + candidate.credits > self.request.max_credits + 1e-9:
                reasons.append("maximum credits exceeded")
            if any(_overlap(a, b) for a in candidate.meetings for b in self._slots):
                reasons.append("schedule conflict")
            rule_reasons, rule_warnings = academics[action.course_id]
            reasons.extend(rule_reasons)
            warnings.extend(rule_warnings)
            self._reasons.append(tuple(dict.fromkeys(reasons)))
            self._action_warnings.append(tuple(dict.fromkeys(warnings)))
        satisfied = self._requirements_satisfied()
        self._dead_end = not satisfied and not any(not reasons for reasons in self._reasons)
        if self._terminated or self._truncated:
            stop_reasons = ("episode has ended",)
        elif not satisfied and not self._dead_end:
            stop_reasons = ("STOP requires all requested courses and minimum credits",)
        else:
            stop_reasons = ()
        self._reasons.append(stop_reasons)
        self._action_warnings.append(())
        self._mask = tuple(not reasons for reasons in self._reasons)

    def action_mask(self) -> tuple[bool, ...]:
        return self._mask

    def _requirements_satisfied(self) -> bool:
        return (set(self.request.required) <= self._selected_ids
                and self._credits + 1e-9 >= self.request.min_credits)

    def sample_action(self, *, include_stop: bool = True) -> int:
        """Sample a masked action from this environment's reproducible RNG."""
        eligible = [i for i, allowed in enumerate(self._mask)
                    if allowed and (include_stop or i != self.stop_action)]
        if not eligible and self._mask[self.stop_action]:
            return self.stop_action
        if not eligible:
            raise RuntimeError("No actions remain after termination; reset the environment")
        return self._rng.choice(eligible)

    def _observation(self) -> dict:
        return {
            "term": self.request.term,
            "selected_action_indices": tuple(self._selected),
            "selections": tuple({"course_id": self.actions[i].course_id,
                                 "section_ids": self.actions[i].section_ids} for i in self._selected),
            "completed": tuple(sorted(self.request.completed)),
            "credits": self._credits,
            "remaining_credits": self.request.max_credits - self._credits,
            "missing_required": tuple(sorted(set(self.request.required) - self._selected_ids)),
            "terminated": self._terminated,
            "truncated": self._truncated,
        }

    def _info(self) -> dict:
        missing = tuple(sorted(set(self.request.required) - self._selected_ids))
        penalty, breakdown = score_preferences(self._slots, self.request.prefs, self.preference_weights)
        return {
            "action_mask": self._mask,
            "masked_reasons": {i: reasons for i, reasons in enumerate(self._reasons) if reasons},
            "unavailable_courses": dict(self._unavailable),
            "warnings": tuple(self._warnings),
            "requirements_satisfied": self._requirements_satisfied(),
            "dead_end": self._dead_end,
            "failed": self._failed,
            "is_success": self._terminated and not self._failed,
            "terminal_reward": self._score if self._terminated else None,
            "preference_penalty": penalty,
            "preference_breakdown": breakdown,
            "reward_reason": self._reward_reason,
            "stop_is_failure": self._dead_end,
            "missing_required": missing,
            "minimum_credit_shortfall": max(0.0, self.request.min_credits - self._credits),
            "degree_progress": self.degree_progress(),
        }

    def _electives(self, courses: set[str]) -> float:
        uncapped = 0.0
        capped = [0.0 for _ in ELECTIVE_CAPS]
        for cid in sorted(courses):
            subject, number = cid.split()
            if (cid in REQUIRED_COURSES or cid in ELECTIVE_EXCLUSIONS or subject != ELECTIVE_SUBJECT
                    or not number.isdigit() or int(number) <= ELECTIVE_NUMBER_EXCLUSIVE):
                continue
            # Transcript credits are explicit evidence. Fall credits provide only
            # a prototype estimate when a completed elective lacks that evidence.
            value = self.request.completed_credits.get(cid) if cid in self.request.completed else None
            if value is None:
                value = self.catalog.get(cid, {}).get("credits")
            credits = _credit(value) or 0.0
            for i, (group, _) in enumerate(ELECTIVE_CAPS):
                if cid in group:
                    capped[i] += credits
                    break
            else:
                uncapped += credits
        return min(float(ELECTIVE_CREDITS), uncapped + sum(
            min(credits, cap) for credits, (_, cap) in zip(capped, ELECTIVE_CAPS)
        ))

    def degree_progress(self) -> dict:
        """Informational degree estimates; not an independent graduation validator."""
        earned = set(self.request.completed)
        projected = earned | self._selected_ids
        return {
            "checklist_status": "user_confirmed_major_only",
            "earned_required_courses": len(earned & REQUIRED_COURSES.keys()),
            "projected_required_courses": len(projected & REQUIRED_COURSES.keys()),
            "earned_elective_credits": self._electives(earned),
            "projected_elective_credits": self._electives(projected),
            "limitations": ("Degree estimates do not certify degree completion or grade/transfer eligibility.",
                           "Completed elective credits use catalog estimates when transcript credits are missing."),
        }

    def _terminal_success(self) -> bool:
        """Recheck only the existing request, component, conflict and academic rules."""
        if not self._requirements_satisfied():
            return False
        requested = set(self.request.required) | set(self.request.optional)
        seen: set[str] = set()
        slots: list[tuple[str, int, int]] = []
        credits = 0.0
        for index in self._selected:
            if not isinstance(index, Integral) or not 0 <= index < self.stop_action:
                return False
            action, candidate = self.actions[index], self._candidates[index]
            cid = action.course_id
            if (cid not in requested or cid in seen or cid in self.request.completed
                    or candidate.reasons or self._academic(cid)[0]):
                return False
            record = self.catalog[cid]
            chosen = [s for s in record["sections"] if isinstance(s, dict)
                      and str(s.get("id")) in action.section_ids]
            if (len(set(action.section_ids)) != len(action.section_ids)
                    or len(chosen) != len(action.section_ids)
                    or sorted(s["type"] for s in chosen) != sorted(record["required_components"])):
                return False
            if any(_overlap(a, b) for a in candidate.meetings for b in slots):
                return False
            seen.add(cid)
            slots.extend(candidate.meetings)
            credits += candidate.credits
        return (seen == self._selected_ids and set(self.request.required) <= seen
                and math.isfinite(credits) and math.isfinite(self._credits)
                and credits + 1e-9 >= self.request.min_credits
                and credits <= self.request.max_credits + 1e-9
                and math.isclose(credits, self._credits, rel_tol=0, abs_tol=1e-9))

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        if isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < len(self.actions):
            info = self._info()
            info.update(invalid_action=True, reward_reason="invalid_action",
                        rejection_reasons=("action must be an in-range integer index",))
            return self._observation(), -1.0, self._terminated, self._truncated, info
        action = int(action)
        if not self._mask[action]:
            info = self._info()
            info.update(invalid_action=True, reward_reason="invalid_action", rejection_reasons=self._reasons[action])
            return self._observation(), -1.0, self._terminated, self._truncated, info
        if action == self.stop_action:
            missing = set(self.request.required) - self._selected_ids
            shortfall = max(0.0, self.request.min_credits - self._credits)
            self._failed = not self._terminal_success()
            penalty, _ = score_preferences(self._slots, self.request.prefs, self.preference_weights)
            reward = -10.0 if self._failed else 8.0 + 20.0 / (penalty + 10.0)
            self._reward_reason = "failure_stop" if self._failed else "success_stop"
            if missing:
                self._warnings.append("STOP with missing required courses: " + ", ".join(sorted(missing)))
            if shortfall:
                self._warnings.append(f"STOP below minimum credits by {shortfall:g}")
            if self._dead_end:
                self._warnings.append("Failed terminal dead end: no feasible course actions satisfy the remaining request")
            elif self._failed:
                self._warnings.append("STOP failed existing schedule constraints")
            self._terminated = True
        else:
            descriptor, candidate = self.actions[action], self._candidates[action]
            self._selected.append(action)
            self._selected_ids.add(descriptor.course_id)
            self._slots.extend(candidate.meetings)
            self._credits += candidate.credits
            self._warnings.extend(w for w in self._action_warnings[action] if w not in self._warnings)
            reward = 0.0
            self._reward_reason = "course_selected"
        self._score += reward
        self._refresh()
        info = self._info()
        info["invalid_action"] = False
        return self._observation(), float(reward), self._terminated, self._truncated, info

    def schedule(self) -> Schedule:
        return Schedule(self.request.term, tuple(
            CourseSelection(self.actions[i].course_id, self.actions[i].section_ids)
            for i in self._selected
        ), method="rl", score=self._score, warnings=tuple(self._warnings))
