"""Tests for the breaking-point reporting rule."""

import pytest

from murk.analyze import class_eligibility, eligibility_table

CLASSES = ["fish", "crab", "shrimp"]


def test_rule_needs_enough_objects_and_videos():
    found = [("fish", f"v{i % 3}", i) for i in range(30)]          # 30 boxes, 3 videos
    found += [("crab", f"v{i % 2}", i) for i in range(100)]         # many boxes, 2 videos
    found += [("shrimp", f"v{i}", i) for i in range(29)]            # 29 boxes, 29 videos
    counts = class_eligibility(found, CLASSES, min_objects=30, min_videos=3)
    assert counts["fish"].eligible
    assert not counts["crab"].eligible
    assert not counts["shrimp"].eligible


def test_tracks_count_distinct_video_and_id():
    # same object in 40 frames of one video + same ID number in another video = 2 tracks
    found = [("crab", "v1", 7)] * 40 + [("crab", "v2", 7)]
    c = class_eligibility(found, CLASSES, 30, 3)["crab"]
    assert (c.boxes, c.tracks, c.videos) == (41, 2, 2)


def test_every_class_listed_even_when_none_found():
    counts = class_eligibility([], CLASSES, 30, 3)
    assert set(counts) == set(CLASSES)
    assert all(c.boxes == 0 and not c.eligible for c in counts.values())


def test_unknown_class_rejected():
    with pytest.raises(ValueError):
        class_eligibility([("whale", "v1", 1)], CLASSES, 30, 3)


def test_table_marks_ineligible_classes():
    counts = class_eligibility([("fish", "v1", 1)], CLASSES, 30, 3)
    table = eligibility_table(counts, 30, 3)
    assert "too few to conclude" in table and "| fish | 1 | 1 | 1 |" in table
