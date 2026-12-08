"""Grid and bisection search for per-object breaking points.

The search never runs a detector itself. It takes a ``found`` function
``found(frame, s, sigma) -> set of object ids detected`` (matching lives in detect.py),
wraps it in :class:`DetectionCache` so that one detector call on a degraded frame serves
every object in that frame, and finds for each object and blur level the lowest murk
strength s at which the object is lost.

Outcomes per (object, sigma):
- ``break``:        lost somewhere in (0, s_max]; ``s_break`` is the lowest s found to lose it,
                    within ``tolerance`` of the true threshold.
- ``lost_at_zero``: already lost at s = 0 for this sigma; ``s_break`` is None.
- ``survives_max``: still found at s = s_max; ``s_break`` is None (never recorded as s_max).
``non_monotonic`` is True when the coarse scan sees the object found again after a loss.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

FoundFn = Callable[[Hashable, float, float], Iterable[Hashable]]

BREAK = "break"
LOST_AT_ZERO = "lost_at_zero"
SURVIVES_MAX = "survives_max"

# Float parameters are rounded to this many decimals to form cache keys, so that
# 0.1 + 0.2 and 0.3 hit the same entry.
_KEY_DECIMALS = 6


class DetectionCache:
    """Memoise ``found(frame, s, sigma)``; counts real calls and total lookups."""

    def __init__(self, found: FoundFn) -> None:
        self._found = found
        self._store: dict[tuple[Hashable, float, float], frozenset] = {}
        self.calls = 0
        self.lookups = 0

    def __call__(self, frame: Hashable, s: float, sigma: float) -> frozenset:
        key = (frame, round(float(s), _KEY_DECIMALS), round(float(sigma), _KEY_DECIMALS))
        self.lookups += 1
        if key not in self._store:
            self.calls += 1
            self._store[key] = frozenset(self._found(frame, key[1], key[2]))
        return self._store[key]


@dataclass(frozen=True)
class BreakResult:
    """Search result for one object at one blur level."""

    frame: Hashable
    object_id: Hashable
    sigma: float
    outcome: str
    s_break: float | None
    s_found: float | None  # highest s known to keep the object, just below s_break
    non_monotonic: bool


def s_values(s_max: float, step: float) -> np.ndarray:
    """Evenly spaced s values 0, step, ..., s_max. s_max must be a multiple of step."""
    if step <= 0 or s_max <= 0:
        raise ValueError("step and s_max must be positive")
    n = int(round(s_max / step))
    if not np.isclose(n * step, s_max):
        raise ValueError(f"s_max={s_max} is not a multiple of step={step}")
    return np.round(np.linspace(0.0, s_max, n + 1), _KEY_DECIMALS)


def _bisect(
    found: DetectionCache, frame: Hashable, obj: Hashable, sigma: float,
    lo: float, hi: float, tolerance: float,
) -> tuple[float, float]:
    """Narrow [lo, hi] (found at lo, lost at hi) until hi - lo <= tolerance."""
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if obj in found(frame, mid, sigma):
            lo = mid
        else:
            hi = mid
    return lo, hi


def search_frame(
    found: DetectionCache,
    frame: Hashable,
    object_ids: Sequence[Hashable],
    sigma: float,
    s_max: float,
    coarse_step: float,
    tolerance: float,
) -> list[BreakResult]:
    """Find the breaking point of every object in one frame at one blur level."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    grid = s_values(s_max, coarse_step)
    # One (cached) detector call per coarse s serves all objects in the frame.
    seen = np.array([[obj in found(frame, s, sigma) for s in grid] for obj in object_ids])
    results = []
    for row, obj in zip(seen, object_ids, strict=True):
        lost_idx = np.flatnonzero(~row)
        if lost_idx.size == 0:
            results.append(BreakResult(frame, obj, sigma, SURVIVES_MAX, None, None, False))
            continue
        first = int(lost_idx[0])
        non_monotonic = bool(row[first:].any())
        if first == 0:
            results.append(BreakResult(frame, obj, sigma, LOST_AT_ZERO, None, None, non_monotonic))
            continue
        lo, hi = _bisect(found, frame, obj, sigma, float(grid[first - 1]), float(grid[first]),
                         tolerance)
        results.append(BreakResult(frame, obj, sigma, BREAK, hi, lo, non_monotonic))
    return results


def search_all(
    found: FoundFn | DetectionCache,
    frames: Mapping[Hashable, Sequence[Hashable]],
    blur_levels: Sequence[float],
    s_max: float,
    coarse_step: float,
    tolerance: float,
) -> list[BreakResult]:
    """Run :func:`search_frame` for every frame and blur level. ``frames`` maps frame -> objects."""
    cache = found if isinstance(found, DetectionCache) else DetectionCache(found)
    results: list[BreakResult] = []
    for frame, objects in frames.items():
        for sigma in blur_levels:
            results.extend(
                search_frame(cache, frame, objects, float(sigma), s_max, coarse_step, tolerance)
            )
    return results


def grid_breaking_points(
    found: FoundFn | DetectionCache,
    frames: Mapping[Hashable, Sequence[Hashable]],
    blur_levels: Sequence[float],
    s_max: float,
    s_step: float,
) -> list[BreakResult]:
    """Exhaustive reference: evaluate every s on a fine grid; break = first grid s that loses it.

    Used to check the coarse-scan + bisection search. ``s_found`` is the grid point before.
    """
    cache = found if isinstance(found, DetectionCache) else DetectionCache(found)
    grid = s_values(s_max, s_step)
    results: list[BreakResult] = []
    for frame, objects in frames.items():
        for sigma in blur_levels:
            seen = np.array([[o in cache(frame, s, float(sigma)) for s in grid] for o in objects])
            for row, obj in zip(seen, objects, strict=True):
                lost_idx = np.flatnonzero(~row)
                if lost_idx.size == 0:
                    res = BreakResult(frame, obj, float(sigma), SURVIVES_MAX, None, None, False)
                else:
                    first = int(lost_idx[0])
                    nm = bool(row[first:].any())
                    if first == 0:
                        res = BreakResult(frame, obj, float(sigma), LOST_AT_ZERO, None, None, nm)
                    else:
                        res = BreakResult(frame, obj, float(sigma), BREAK, float(grid[first]),
                                          float(grid[first - 1]), nm)
                results.append(res)
    return results
