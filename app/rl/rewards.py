from __future__ import annotations

import math
from numbers import Real
import re
import sys
from typing import Iterable, Mapping


DEFAULT_PREFERENCE_WEIGHTS = {
    "early": 2.0, "late": 2.0, "avoid": 10.0, "campus": 3.0, "gap": 1.0,
}
_DAYS = frozenset(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))
_MAX = sys.float_info.max


def normalize_preference_weights(weights: Mapping[str, float] | None = None) -> dict[str, float]:
    """Merge partial weights with defaults; reject unknown, negative/nonfinite values."""
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError("preference weights must be a mapping")
    result = dict(DEFAULT_PREFERENCE_WEIGHTS)
    for key, value in (weights or {}).items():
        if key not in result:
            raise ValueError(f"Unknown preference weight: {key}")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Preference weight {key} must be finite and nonnegative")
        try:
            value = float(value)
        except (OverflowError, ValueError):
            raise ValueError(f"Preference weight {key} must be finite and nonnegative") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Preference weight {key} must be finite and nonnegative")
        result[key] = value
    return result


def _minutes(value: object) -> int | None:
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        return None
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


def score_preferences(
    meetings: Iterable[tuple[str, int, int]],
    prefs: Mapping[str, object],
    weights: Mapping[str, float] | None = None,
) -> tuple[float, dict]:
    """Return finite nonnegative penalty and a fresh, deterministic breakdown.

    Meetings use exact minutes since midnight. Early/late/avoid units count each
    day/time block starting before earliest_start, ending after latest_end, or
    on avoid_days, respectively. Campus units count distinct meeting days; gap
    units are hours of idle time between sorted classes on the same day. Empty
    preferences still incur campus/gap costs. Unknown preference times are ignored
    just as in the environment; meeting feasibility belongs to the environment.
    Breakdown entries are weighted costs, with raw units and effective weights.
    Astronomical costs saturate at the largest finite float, including their sum.
    """
    effective = normalize_preference_weights(weights)
    ordered = sorted(meetings)
    earliest, latest = _minutes(prefs.get("earliest_start")), _minutes(prefs.get("latest_end"))
    avoided = prefs.get("avoid_days", ())
    avoided = set(avoided) & _DAYS if isinstance(avoided, (list, tuple, set, frozenset)) else set()
    units = dict(early=0, late=0, avoid=0, campus=0, gap=0.0)
    ends: dict[str, int] = {}
    gap_minutes = 0
    for day, start, end in ordered:
        if (day not in _DAYS or isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start < end <= 24 * 60):
            raise ValueError("Meetings require a known day and valid integer start/end minutes")
        units["early"] += int(earliest is not None and start < earliest)
        units["late"] += int(latest is not None and end > latest)
        units["avoid"] += int(day in avoided)
        if day in ends:
            gap_minutes += max(0, start - ends[day])
        ends[day] = max(end, ends.get(day, end))
    units["campus"] = len(ends)
    units["gap"] = gap_minutes / 60.0
    breakdown = {}
    penalty = 0.0
    for key, weight in effective.items():
        count = units[key]
        cost = _MAX if count > 1 and weight > _MAX / count else weight * count
        breakdown[key] = cost
        penalty = _MAX if penalty > _MAX - cost else penalty + cost
    breakdown.update(units=units, weights=effective)
    return penalty, breakdown
