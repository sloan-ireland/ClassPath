from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
from typing import Mapping, Protocol
from weakref import WeakKeyDictionary

from gymnasium import spaces
import numpy as np

from .environment import SchedulingEnv, _minutes, _section_times
from .rules import evaluate_rule


class ObservationEncoder(Protocol):
    def observation_space(self, capacity: int) -> spaces.Space: ...

    def encode(self, env: SchedulingEnv, observation: Mapping, capacity: int): ...


class BasicEncoder:
    """Float32 vector: credits/min/max/required-count/progress, presence, selected.

    Candidate slots use the core environment's deterministic combination order.
    Padding is zero; a selected course marks only its chosen combination slot.
    Values are raw counts/credits, not a finalized neural representation.
    """

    def observation_space(self, capacity: int) -> spaces.Box:
        return spaces.Box(0.0, np.inf, shape=(5 + 2 * capacity,), dtype=np.float32)

    def encode(self, env: SchedulingEnv, observation: Mapping, capacity: int) -> np.ndarray:
        result = np.zeros(5 + 2 * capacity, dtype=np.float32)
        required = len(set(env.request.required))
        result[:5] = (observation["credits"], env.request.min_credits,
                      env.request.max_credits, required,
                      required - len(observation["missing_required"]))
        result[5:5 + env.stop_action] = 1
        for index in observation["selected_action_indices"]:
            result[5 + capacity + index] = 1
        return result


DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
GLOBAL_FEATURES = (
    "credits", "min_credits", "max_credits", "remaining_required", "remaining_optional",
    "earliest_start", "earliest_start_specified", "latest_end", "latest_end_specified",
    "stop_legal", "terminated", "truncated", "candidate_count", "selected_count",
) + tuple(f"avoid_{day}" for day in DAYS) + tuple(
    f"occupancy_{day}_{slot:02d}" for day in DAYS for slot in range(96)
)
CANDIDATE_FEATURES = (
    "presence", "required", "optional", "credits", "prerequisite_true",
    "prerequisite_false", "prerequisite_unknown", "selected", "legal",
    "early_violation", "late_violation", "avoid_violation",
    "same_course_legal_alternatives", "required_legal_option_conflicts",
    "blocked_required_courses", "asynchronous", "unknown_times", "padding",
)
MEETING_FEATURES = ("presence", "day", "start", "end")
_CF = {name: index for index, name in enumerate(CANDIDATE_FEATURES)}


def _capacity(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("capacity must be a nonnegative integer")
    return int(value)


def _bounded(value: float, scale: float, name: str) -> float:
    if not math.isfinite(value) or not 0 <= value <= scale:
        raise ValueError(f"{name}={value} exceeds bounded scale {scale}; choose a larger explicit scale/capacity")
    return value / scale


@dataclass(frozen=True)
class _StaticLayout:
    # Only structural data lives here; never retain a strong reference to a core.
    meetings: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    days: np.ndarray
    present: np.ndarray
    asynchronous: np.ndarray
    unknown_times: np.ndarray
    course_masks: dict[str, int]
    conflicts: tuple[int, ...]


class SchedulingEncoder:
    """Bounded dict observation with stable action rows and exact-time relations.

    Default four meeting rows cover the scoped Fall/Spring maximum of three
    day triples, with one spare. Every lecture/recitation/lab day triple gets a
    row, including multiple meetings on one day. Overflow raises, even for a
    masked candidate. A row is [presence, Monday=0..Sunday=1, start/1440,
    end/1440]; presence disambiguates Monday from padding. No rows represent
    STOP: its action index is the adapter's capacity and legality is global.

    Credits use an explicit fixed scale (36 by default), never clipping.
    Counts use max(capacity, 1), including courses without candidate options.
    Early/late deficits sum exact minutes divided by max_meetings*1440;
    avoided-day triples divide by max_meetings. These are observations only.
    Same-course alternatives exclude self. Conflict options and blocked courses
    concern remaining required OTHER courses and their currently legal options;
    a blocked course must have at least one such option. Occupancy marks touched
    quarter-hour cells; exact half-open core intervals govern all relations.

    Structural day rows and exact conflict bitsets are cached per core with weak
    keys, independently of padded capacity. Core catalog/actions are fixed for
    its lifetime. Legal masks, selected rows, preferences, grades/overrides and
    remaining counts are read afresh on every encode, including after reset.
    """

    global_features = GLOBAL_FEATURES
    candidate_features = CANDIDATE_FEATURES
    meeting_features = MEETING_FEATURES

    def __init__(self, *, max_meetings: int = 4, credit_scale: float = 36.0):
        if isinstance(max_meetings, bool) or not isinstance(max_meetings, Integral) or max_meetings < 1:
            raise ValueError("max_meetings must be a positive integer")
        if isinstance(credit_scale, bool) or not math.isfinite(credit_scale) or credit_scale <= 0:
            raise ValueError("credit_scale must be finite and positive")
        self.max_meetings = int(max_meetings)
        self.credit_scale = float(credit_scale)
        self._cache: WeakKeyDictionary[SchedulingEnv, _StaticLayout] = WeakKeyDictionary()

    @property
    def metadata(self) -> dict:
        return dict(schema="classpath.scheduling.v1", global_features=list(GLOBAL_FEATURES),
                    candidate_features=list(CANDIDATE_FEATURES), meeting_features=list(MEETING_FEATURES),
                    max_meetings=self.max_meetings, credit_scale=self.credit_scale)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def observation_space(self, capacity: int = 2048) -> spaces.Dict:
        capacity = _capacity(capacity)
        return spaces.Dict({
            "globals": spaces.Box(0, 1, shape=(len(GLOBAL_FEATURES),), dtype=np.float32),
            "candidates": spaces.Box(0, 1, shape=(capacity, len(CANDIDATE_FEATURES)), dtype=np.float32),
            "meetings": spaces.Box(0, 1, shape=(capacity, self.max_meetings, 4), dtype=np.float32),
        })

    def _layout(self, core: SchedulingEnv) -> _StaticLayout:
        cached = self._cache.get(core)
        if cached is not None:
            return cached
        n, width = core.stop_action, self.max_meetings
        rows = np.zeros((n, width, 4), dtype=np.float32)
        starts, ends = np.zeros((n, width), dtype=np.int32), np.zeros((n, width), dtype=np.int32)
        days = np.zeros((n, width), dtype=np.int8)
        present = np.zeros((n, width), dtype=np.bool_)
        asynchronous, unknown = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
        course_masks: dict[str, int] = {}
        by_day: dict[str, list[tuple[int, int, int]]] = {day: [] for day in DAYS}
        for i, (action, candidate) in enumerate(zip(core.actions, core._candidates)):
            if len(candidate.meetings) > width:
                raise ValueError(f"Candidate {i} {action.course_id} has {len(candidate.meetings)} day triples; "
                                 f"max_meetings={width}. No meetings were discarded.")
            course_masks[action.course_id] = course_masks.get(action.course_id, 0) | (1 << i)
            sections = [s for s in core.catalog[action.course_id]["sections"]
                        if isinstance(s, dict) and str(s.get("id")) in action.section_ids]
            asynchronous[i] = any(s.get("schedule_type") == "asynchronous" for s in sections)
            unknown[i] = any(_section_times(s)[1] for s in sections)
            for j, (day, start, end) in enumerate(candidate.meetings):
                day_index = DAYS.index(day)
                rows[i, j] = (1, day_index / 6, start / 1440, end / 1440)
                starts[i, j], ends[i, j], days[i, j], present[i, j] = start, end, day_index, True
                by_day[day].append((start, end, i))
        # Sweep actual meetings. Active intervals overlap iff end > next start,
        # exactly the core's _overlap half-open rule. Store actual-N bitsets,
        # not capacity squared, and omit own-course pairs from the outset.
        conflicts = [0] * n
        for intervals in by_day.values():
            active: list[tuple[int, int]] = []
            for start, end, i in sorted(intervals):
                active = [(other_end, k) for other_end, k in active if other_end > start]
                for _, k in active:
                    if core.actions[i].course_id != core.actions[k].course_id:
                        conflicts[i] |= 1 << k
                        conflicts[k] |= 1 << i
                active.append((end, i))
        cached = _StaticLayout(rows, starts, ends, days, present, asynchronous, unknown,
                               course_masks, tuple(conflicts))
        self._cache[core] = cached
        return cached

    def encode(self, core: SchedulingEnv, observation: Mapping, capacity: int = 2048) -> dict[str, np.ndarray]:
        capacity = _capacity(capacity)
        n, denominator = core.stop_action, max(capacity, 1)
        if n > capacity:
            raise ValueError(f"{n} candidates exceed capacity={capacity}. No candidates were discarded.")
        layout = self._layout(core)
        request = core.request
        selected = set(observation["selected_action_indices"])
        selected_courses = {core.actions[i].course_id for i in selected}
        required, optional = set(request.required), set(request.optional)
        remaining = required - selected_courses
        legal = core.action_mask()
        earliest, latest = _minutes(request.prefs.get("earliest_start")), _minutes(request.prefs.get("latest_end"))
        avoided = request.prefs.get("avoid_days", [])
        avoided = set(avoided) & set(DAYS) if isinstance(avoided, (list, tuple, set)) else set()
        globals_ = np.zeros(len(GLOBAL_FEATURES), dtype=np.float32)
        globals_[:14] = (
            _bounded(observation["credits"], self.credit_scale, "credits"),
            _bounded(request.min_credits, self.credit_scale, "min_credits"),
            _bounded(request.max_credits, self.credit_scale, "max_credits"),
            _bounded(len(remaining), denominator, "remaining_required"),
            _bounded(len(optional - selected_courses), denominator, "remaining_optional"),
            (earliest or 0) / 1440, earliest is not None,
            (latest or 0) / 1440, latest is not None,
            legal[n], observation["terminated"], observation["truncated"],
            n / denominator, len(selected) / denominator,
        )
        globals_[14:21] = [day in avoided for day in DAYS]
        occupancy = globals_[21:].reshape(7, 96)
        for i in selected:
            for day, start, end in core._candidates[i].meetings:
                occupancy[DAYS.index(day), start // 15:(end + 14) // 15] = 1
        candidates = np.zeros((capacity, len(CANDIDATE_FEATURES)), dtype=np.float32)
        candidates[n:, _CF["padding"]] = 1
        meetings = np.zeros((capacity, self.max_meetings, 4), dtype=np.float32)
        meetings[:n] = layout.meetings
        legal_bits = sum(1 << i for i in range(n) if legal[i])
        required_options = {cid: mask & legal_bits for cid, mask in layout.course_masks.items()
                            if cid in remaining and mask & legal_bits}
        all_required_options = 0
        for mask in required_options.values():
            all_required_options |= mask
        grades = {cid: grade for cid, grade in request.completed_grades.items() if cid in request.completed}
        prerequisites = {}
        for cid in layout.course_masks:
            override = request.academic_rules.get(cid, {})
            rule = (override["prerequisites"] if isinstance(override, dict) and "prerequisites" in override
                    else core.catalog[cid].get("prerequisites"))
            prerequisites[cid] = evaluate_rule(rule, set(request.completed), grades).status
        early = (np.maximum(earliest - layout.starts, 0) * layout.present).sum(axis=1) if earliest is not None else np.zeros(n)
        late = (np.maximum(layout.ends - latest, 0) * layout.present).sum(axis=1) if latest is not None else np.zeros(n)
        avoid_bits = np.array([day in avoided for day in DAYS], dtype=np.bool_)
        avoid_counts = (avoid_bits[layout.days] & layout.present).sum(axis=1)
        for i, (action, candidate) in enumerate(zip(core.actions, core._candidates)):
            cid, conflicts = action.course_id, layout.conflicts[i]
            status = prerequisites[cid]
            blocked = sum(cid != other and (conflicts & mask) == mask
                          for other, mask in required_options.items())
            candidates[i] = (
                1, cid in required, cid in optional,
                _bounded(candidate.credits, self.credit_scale, f"candidate {i} credits"),
                status is True, status is False, status is None, i in selected, legal[i],
                early[i] / (self.max_meetings * 1440), late[i] / (self.max_meetings * 1440),
                avoid_counts[i] / self.max_meetings,
                ((layout.course_masks[cid] & legal_bits & ~(1 << i)).bit_count()) / denominator,
                (conflicts & all_required_options).bit_count() / denominator,
                blocked / denominator, layout.asynchronous[i], layout.unknown_times[i], 0,
            )
        return {"globals": globals_, "candidates": candidates, "meetings": meetings}
