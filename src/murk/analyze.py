"""Summaries and statistics of breaking points.

Reporting rule (configs/default.yaml, ``report``): a class's breaking points are reported
only if enough of its objects were found in the clean frames, from enough videos.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassCounts:
    """Clean-detected objects of one class and whether the reporting rule is met."""

    cls: str
    boxes: int     # found objects, one per frame they appear in
    tracks: int    # distinct (video, object ID) pairs among them
    videos: int
    eligible: bool


def class_eligibility(
    found: Iterable[tuple[str, str, int]],
    classes: Sequence[str],
    min_objects: int,
    min_videos: int,
) -> dict[str, ClassCounts]:
    """Apply the reporting rule.

    ``found`` holds one (class, video, object_id) tuple per object found in a clean frame.
    A class is eligible if it has at least ``min_objects`` found objects (boxes) from at
    least ``min_videos`` videos. Every class in ``classes`` gets an entry, even with 0 found.
    """
    boxes: dict[str, int] = {c: 0 for c in classes}
    tracks: dict[str, set] = {c: set() for c in classes}
    videos: dict[str, set] = {c: set() for c in classes}
    for cls, video, object_id in found:
        if cls not in boxes:
            raise ValueError(f"unknown class {cls!r}")
        boxes[cls] += 1
        tracks[cls].add((video, object_id))
        videos[cls].add(video)
    return {
        c: ClassCounts(c, boxes[c], len(tracks[c]), len(videos[c]),
                       boxes[c] >= min_objects and len(videos[c]) >= min_videos)
        for c in classes
    }


def eligibility_table(counts: dict[str, ClassCounts], min_objects: int, min_videos: int) -> str:
    """Markdown table of the reporting rule per class."""
    lines = [f"Rule: report a class only if >= {min_objects} objects are found clean, "
             f"from >= {min_videos} videos.", "",
             "| class | found objects (boxes) | distinct tracks | videos | breaking points |",
             "|---|---:|---:|---:|---|"]
    for c in counts.values():
        verdict = "reported" if c.eligible else "too few to conclude (counts only)"
        lines.append(f"| {c.cls} | {c.boxes} | {c.tracks} | {c.videos} | {verdict} |")
    return "\n".join(lines)


@dataclass(frozen=True)
class Agreement:
    """Bisection vs reference grid over the same (object, blur) pairs."""

    pairs: int
    outcome_agree: int
    both_break: int
    within: int                       # both break and |diff| <= max_diff
    diffs: tuple[float, ...]          # s_break(bisection) - s_break(grid), both-break pairs
    confusion: dict                   # (bisection outcome, grid outcome) -> count

    @property
    def outcome_share(self) -> float:
        return self.outcome_agree / self.pairs if self.pairs else float("nan")

    @property
    def within_share(self) -> float:
        return self.within / self.both_break if self.both_break else float("nan")


def compare_search(
    bisection: dict, grid: dict, max_diff: float, keys: Iterable | None = None
) -> Agreement:
    """Compare results keyed alike; each value is (outcome, s_break or None).

    ``keys`` restricts the comparison (e.g. to non-monotonic pairs); default all shared keys.
    Raises if the two do not cover the same keys.
    """
    if set(bisection) != set(grid):
        raise ValueError("bisection and grid results cover different (object, blur) pairs")
    keys = list(bisection) if keys is None else list(keys)
    confusion: dict = {}
    agree = both = within = 0
    diffs = []
    for k in keys:
        (ob, sb), (og, sg) = bisection[k], grid[k]
        confusion[(ob, og)] = confusion.get((ob, og), 0) + 1
        agree += ob == og
        if ob == og == "break":
            both += 1
            d = float(sb) - float(sg)
            diffs.append(d)
            within += abs(d) <= max_diff + 1e-9
    return Agreement(len(keys), agree, both, within, tuple(diffs), confusion)


def loss_s(outcome: str, s_break: float | None) -> float:
    """Murk strength at which an object is lost: lost_at_zero -> 0, survives_max -> +inf."""
    if outcome == "lost_at_zero":
        return 0.0
    if outcome == "survives_max":
        return float("inf")
    if outcome == "break":
        return float(s_break)
    raise ValueError(f"unknown outcome {outcome!r}")


def median_loss_s(values: Iterable[float], s_max: float) -> str:
    """Median over ALL objects (lost at zero = 0, surviving = above s_max).

    Returns '>s_max' when at least half survive, '-' with no objects.
    """
    v = sorted(values)
    if not v:
        return "-"
    m = float(np.median(v))
    return f">{s_max:g}" if not np.isfinite(m) else f"{m:.2f}"


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation (average ranks for ties; +inf ranks highest). NaN if undefined."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("a and b differ in length")
    if len(a) < 3:
        return float("nan")
    ra, rb = _average_ranks(a), _average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ranks of ties (works for inf too)
        tie = x == v
        ranks[tie] = ranks[tie].mean()
    return ranks


def paired_shift(main: Sequence[float], other: Sequence[float], tol: float) -> tuple[int, int, int]:
    """Counts of objects lost earlier / about the same (|diff| <= tol) / later in ``other``.

    Values are loss s (0 for lost at zero, +inf for surviving); two +inf count as the same.
    """
    earlier = same = later = 0
    for m, o in zip(main, other, strict=True):
        if m == o or abs(o - m) <= tol + 1e-9:
            same += 1
        elif o < m:
            earlier += 1
        else:
            later += 1
    return earlier, same, later


# ---------------------------------------------------------------- Phase 6 summaries
# Loss s per object (see loss_s): 0 = lost at s = 0, +inf = still found at s_max.


def share_detected(loss_values: Sequence[float], s_grid: Sequence[float]) -> np.ndarray:
    """Share of objects still detected at each s: an object counts as detected while s < loss s.

    lost_at_zero (loss 0) is lost at every s including 0; survives_max (+inf) is detected
    at every s up to s_max. Empty input gives NaN.
    """
    v = np.asarray(loss_values, dtype=float)
    s = np.asarray(s_grid, dtype=float)
    if not len(v):
        return np.full(len(s), np.nan)
    return (v[None, :] > s[:, None] + 1e-9).mean(axis=1)


def median_or_inf(values: Sequence[float]) -> float:
    """Median of loss values; +inf when at least half survive (no interpolation with inf)."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        return float("nan")
    return float(np.quantile(v, 0.5, method="inverted_cdf"))


def distinct_resamples(n_videos: int) -> int:
    """Number of different multisets a bootstrap over n videos can draw: C(2n-1, n)."""
    from math import comb
    return comb(2 * n_videos - 1, n_videos) if n_videos > 0 else 0


def video_bootstrap(
    values_by_video: dict[str, Sequence[float]],
    n_boot: int,
    seed: int,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the median, resampling whole videos with replacement.

    All objects of a drawn video enter together (a cluster bootstrap), so near-duplicate
    frames of one video do not count as independent. Uses quantiles without interpolation,
    so +inf (surviving) medians are handled. Returns (low, high); NaN for no videos.
    """
    videos = [np.asarray(v, dtype=float) for v in values_by_video.values() if len(v)]
    if not videos:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(videos), len(videos))
        meds[b] = median_or_inf(np.concatenate([videos[i] for i in pick]))
    alpha = (1 - ci) / 2
    return (float(np.quantile(meds, alpha, method="inverted_cdf")),
            float(np.quantile(meds, 1 - alpha, method="inverted_cdf")))


def tertile_edges(values: Sequence[float]) -> tuple[float, float]:
    """Cut points splitting values into thirds (1/3 and 2/3 quantiles)."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        raise ValueError("no values")
    return float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))


def tertile(value: float, edges: tuple[float, float]) -> int:
    """0 = lowest third (value <= first edge), 1 = middle, 2 = highest third."""
    return 0 if value <= edges[0] else (1 if value <= edges[1] else 2)


def rms_contrast(gray: np.ndarray, boxes_xyxy: Sequence[Sequence[float]] = ()) -> float:
    """RMS contrast: standard deviation of grey levels (0-1) outside all boxes."""
    g = np.asarray(gray, dtype=float)
    if g.max() > 1:
        g = g / 255.0
    h, w = g.shape
    mask = np.ones((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes_xyxy:
        c1, r1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        c2, r2 = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        mask[r1:r2, c1:c2] = False
    px = g[mask] if mask.any() else g.ravel()
    return float(px.std())
