"""Tests for murk.search using a fake detector (no dataset or GPU needed)."""

from collections.abc import Callable

import pytest

import murk
from murk.search import (
    BREAK,
    LOST_AT_ZERO,
    SURVIVES_MAX,
    DetectionCache,
    grid_breaking_points,
    s_values,
    search_all,
)

CFG = murk.load_config()
S_MAX = CFG["degrade"]["s_max"]
STEP = CFG["search"]["coarse_step"]
TOL = CFG["search"]["tolerance"]
BLUR = CFG["search"]["blur_levels"]


def fake_detector(rules: dict[str, Callable[[float, float], bool]]):
    """Return found(frame, s, sigma) -> set of objects whose rule says 'still detected'."""
    calls: list[tuple] = []

    def found(frame, s, sigma):
        calls.append((frame, s, sigma))
        return {obj for obj, rule in rules.items() if rule(s, sigma)}

    found.calls = calls
    return found


def run(rules, blur=(0.0,)):
    found = fake_detector(rules)
    results = search_all(found, {"f0": list(rules)}, blur, S_MAX, STEP, TOL)
    return {(r.object_id, r.sigma): r for r in results}, found


@pytest.mark.parametrize("threshold", [0.01, 0.37, 1.0, 1.37, 2.26, 2.99])
def test_known_threshold_recovered(threshold: float) -> None:
    res, _ = run({"a": lambda s, sg: s < threshold})
    r = res[("a", 0.0)]
    assert r.outcome == BREAK
    assert not r.non_monotonic
    assert r.s_found < threshold <= r.s_break
    assert r.s_break - threshold <= TOL


def test_threshold_depends_on_blur() -> None:
    res, _ = run({"a": lambda s, sg: s < 2.0 - 0.2 * sg}, blur=BLUR)
    for sg in BLUR:
        assert abs(res[("a", float(sg))].s_break - (2.0 - 0.2 * sg)) <= TOL


def test_never_lost_is_survives_max_not_s_max() -> None:
    res, _ = run({"a": lambda s, sg: True})
    r = res[("a", 0.0)]
    assert r.outcome == SURVIVES_MAX
    assert r.s_break is None
    assert r.s_break != S_MAX


def test_lost_at_zero() -> None:
    res, _ = run({"a": lambda s, sg: False})
    r = res[("a", 0.0)]
    assert r.outcome == LOST_AT_ZERO
    assert r.s_break is None


def test_non_monotonic_flagged() -> None:
    # Lost on [1.0, 1.6), detected again from 1.6 upwards.
    res, _ = run({"a": lambda s, sg: s < 1.0 or s >= 1.6})
    r = res[("a", 0.0)]
    assert r.non_monotonic
    assert r.outcome == BREAK
    assert abs(r.s_break - 1.0) <= TOL


def test_monotonic_object_not_flagged() -> None:
    res, _ = run({"a": lambda s, sg: s < 1.1})
    assert not res[("a", 0.0)].non_monotonic


def test_cache_reduces_detector_calls() -> None:
    # Five objects in one frame: coarse scan must cost one call per s value, not per object.
    rules = {f"o{i}": (lambda t: lambda s, sg: s < t)(0.4 + 0.5 * i) for i in range(5)}
    found = fake_detector(rules)
    cache = DetectionCache(found)
    search_all(cache, {"f0": list(rules)}, [0.0], S_MAX, STEP, TOL)
    assert cache.calls == len(found.calls)
    assert cache.calls < cache.lookups
    n_coarse = len(s_values(S_MAX, STEP))
    assert cache.lookups - cache.calls >= (len(rules) - 1) * n_coarse
    # No (frame, s, sigma) is ever sent to the detector twice.
    assert len(set(found.calls)) == len(found.calls)


def test_cache_key_rounding() -> None:
    found = fake_detector({"a": lambda s, sg: True})
    cache = DetectionCache(found)
    cache("f", 0.1 + 0.2, 0.0)
    cache("f", 0.3, 0.0)
    assert cache.calls == 1


def test_grid_and_bisection_agree() -> None:
    thresholds = {"a": 0.33, "b": 1.42, "c": 2.71}
    rules = {k: (lambda t: lambda s, sg: s < t)(v) for k, v in thresholds.items()}
    rules["d"] = lambda s, sg: True
    frames = {"f0": list(rules)}
    grid_step = CFG["search"]["grid_s_step"]
    bis_rows = search_all(fake_detector(rules), frames, [0.0], S_MAX, STEP, TOL)
    grid_rows = grid_breaking_points(fake_detector(rules), frames, [0.0], S_MAX, grid_step)
    bis = {r.object_id: r for r in bis_rows}
    grid = {r.object_id: r for r in grid_rows}
    for obj in rules:
        assert bis[obj].outcome == grid[obj].outcome
        if bis[obj].outcome == BREAK:
            assert abs(bis[obj].s_break - grid[obj].s_break) <= TOL + grid_step


def test_s_values_rejects_bad_step() -> None:
    with pytest.raises(ValueError):
        s_values(3.0, 0.7)
