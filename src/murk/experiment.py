"""Frame sampling and unit conversion for the Phase 5 experiments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def sample_frames(frames: Iterable[tuple[str, int]], step: int) -> list[tuple[str, int]]:
    """Every ``step``-th frame of each video, starting with its first frame.

    ``frames`` holds (video, 1-based index) pairs. Returns them sorted by video and index.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    by_video: dict[str, list[int]] = {}
    for video, index in frames:
        by_video.setdefault(video, []).append(index)
    out = []
    for video in sorted(by_video):
        out += [(video, i) for i in sorted(by_video[video])[::step]]
    return out


def evenly_spaced(items: Sequence, n: int) -> list:
    """About ``n`` items spread evenly over ``items`` (all of them if there are fewer)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(items) <= n:
        return list(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def applied_sigma(sigma_original: float, frame_width: int, original_width: int) -> float:
    """Blur sigma in pixels of the processed frame, given sigma at the original video size."""
    return float(sigma_original) * frame_width / original_width
