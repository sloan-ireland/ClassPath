from copy import deepcopy
import math
import sys

import pytest

from app.rl.rewards import normalize_preference_weights, score_preferences


def test_default_penalty_units_and_pure_input_order_independence():
    meetings = [("Tue", 1000, 1100), ("Mon", 600, 660), ("Mon", 480, 540)]
    prefs = {"earliest_start": "09:00", "latest_end": "18:00", "avoid_days": ["Mon"]}
    before = deepcopy((meetings, prefs))
    penalty, details = score_preferences(meetings, prefs)
    assert details["units"] == dict(early=1, late=1, avoid=2, campus=2, gap=1)
    assert {k: details[k] for k in details["units"]} == dict(early=2, late=2, avoid=20, campus=6, gap=1)
    assert penalty == 31
    assert (penalty, details) == score_preferences(reversed(meetings), prefs)
    assert (meetings, prefs) == before


def test_exact_minute_sorting_gaps_and_threshold_boundaries():
    meetings = [("Mon", 9 * 60 + 45, 10 * 60), ("Mon", 9 * 60 + 5, 9 * 60 + 20),
                ("Tue", 9 * 60 + 5, 10 * 60)]
    penalty, details = score_preferences(meetings, {"earliest_start": "09:05", "latest_end": "10:00"})
    assert details["units"]["gap"] == 25 / 60
    assert details["early"] == details["late"] == 0
    assert details["campus"] == 6
    assert penalty == pytest.approx(6 + 25 / 60)
    assert score_preferences([("Mon", 600, 660), ("Mon", 660, 720)], {})[1]["gap"] == 0


def test_empty_meetings_and_missing_preferences_report_defaults():
    penalty, details = score_preferences([], {})
    assert penalty == 0 and all(value == 0 for value in details["units"].values())
    assert details["weights"] == dict(early=2, late=2, avoid=10, campus=3, gap=1)
    assert score_preferences([("Mon", 600, 660)], {})[0] == 3


def test_more_violations_and_larger_weights_never_reduce_penalty():
    prefs = {"earliest_start": "09:00", "latest_end": "17:00", "avoid_days": ["Tue"]}
    baseline = score_preferences([("Mon", 600, 660)], prefs)[0]
    early = score_preferences([("Mon", 480, 540)], prefs)[0]
    avoided = score_preferences([("Tue", 480, 540)], prefs)[0]
    extra_day = score_preferences([("Tue", 480, 540), ("Mon", 600, 660)], prefs)[0]
    assert baseline < early < avoided < extra_day
    assert score_preferences([("Tue", 480, 540)], prefs, {"avoid": 20})[0] > avoided
    assert score_preferences([("Mon", 1080, 1140)], prefs)[1]["late"] == 2


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), -float("inf"), True, "2", None, 10**1000])
def test_bad_weight_values_rejected(value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        normalize_preference_weights({"early": value})


def test_partial_weights_are_copied_zero_allowed_and_unknown_keys_rejected():
    weights = {"early": 0}
    normalized = normalize_preference_weights(weights)
    assert normalized["early"] == 0 and normalized["avoid"] == 10
    normalized["avoid"] = 0
    assert weights == {"early": 0} and normalize_preference_weights()["avoid"] == 10
    with pytest.raises(ValueError, match="Unknown"):
        normalize_preference_weights({"typo": 1})
    with pytest.raises(ValueError, match="mapping"):
        normalize_preference_weights([1])


def test_extreme_finite_weights_saturate_contributions_and_total():
    meetings = [("Mon", 480, 540), ("Tue", 480, 540)]
    penalty, details = score_preferences(meetings, {"earliest_start": "09:00"},
                                         {"early": 1e308, "campus": 1e308})
    assert penalty == sys.float_info.max
    assert all(math.isfinite(details[k]) and details[k] >= 0 for k in details["units"])
    assert math.isfinite(8 + 20 / (penalty + 10))
