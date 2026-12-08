"""Tests for experiment frame sampling and sigma scaling."""

import pytest

from murk.experiment import applied_sigma, evenly_spaced, sample_frames


def test_sample_frames_takes_every_step_per_video():
    frames = [("b", i) for i in range(1, 11)] + [("a", i) for i in range(5, 0, -1)]
    assert sample_frames(frames, 3) == [("a", 1), ("a", 4), ("b", 1), ("b", 4), ("b", 7), ("b", 10)]


def test_sample_frames_step_one_keeps_all_and_rejects_zero():
    frames = [("v", 2), ("v", 1)]
    assert sample_frames(frames, 1) == [("v", 1), ("v", 2)]
    with pytest.raises(ValueError):
        sample_frames(frames, 0)


def test_evenly_spaced_covers_both_ends():
    items = list(range(100))
    picked = evenly_spaced(items, 5)
    assert picked[0] == 0 and picked[-1] == 99 and len(picked) == 5
    assert evenly_spaced([1, 2], 5) == [1, 2]


def test_applied_sigma_halves_for_half_width_frames():
    assert applied_sigma(8.0, 960, 1920) == 4.0
    assert applied_sigma(0.0, 960, 1920) == 0.0
