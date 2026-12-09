"""Tests for the breaking-point reporting rule and summaries."""

import numpy as np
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


def test_compare_search_counts_agreement_and_diffs():
    from murk.analyze import compare_search
    bis = {1: ("break", 1.0), 2: ("break", 2.0), 3: ("survives_max", None), 4: ("break", 0.5)}
    grd = {1: ("break", 1.05), 2: ("break", 1.5), 3: ("break", 2.9), 4: ("lost_at_zero", None)}
    a = compare_search(bis, grd, max_diff=0.10)
    assert (a.pairs, a.outcome_agree, a.both_break, a.within) == (4, 2, 2, 1)
    assert a.diffs == pytest.approx((-0.05, 0.5))
    assert a.confusion[("survives_max", "break")] == 1
    assert a.outcome_share == 0.5 and a.within_share == 0.5
    sub = compare_search(bis, grd, 0.10, keys=[2])
    assert (sub.pairs, sub.within) == (1, 0)


def test_compare_search_rejects_mismatched_keys():
    from murk.analyze import compare_search
    with pytest.raises(ValueError):
        compare_search({1: ("break", 1.0)}, {2: ("break", 1.0)}, 0.1)


def test_loss_s_and_median_use_all_outcomes():
    from murk.analyze import loss_s, median_loss_s
    vals = [loss_s("lost_at_zero", None), loss_s("break", 1.0), loss_s("break", 2.0),
            loss_s("survives_max", None), loss_s("survives_max", None)]
    assert vals[0] == 0.0 and vals[-1] == float("inf")
    assert median_loss_s(vals, 3.0) == "2.00"          # break-only median would be 1.50
    assert median_loss_s(vals + [float("inf")], 3.0) == ">3"   # half or more survive
    assert median_loss_s([], 3.0) == "-"
    with pytest.raises(ValueError):
        loss_s("unknown", None)


def test_spearman_is_rank_based_and_handles_inf_and_ties():
    from murk.analyze import spearman
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [1, 4, 9, float("inf")]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(0.8660254)
    assert np.isnan(spearman([1, 2], [1, 2]))
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_paired_shift_counts_direction_with_tolerance():
    from murk.analyze import paired_shift
    inf = float("inf")
    main = [1.0, 1.0, 1.0, inf, 0.0]
    other = [0.5, 1.05, 2.0, inf, inf]
    assert paired_shift(main, other, tol=0.1) == (1, 2, 2)


def test_share_detected_counts_lost_at_zero_and_survivors():
    from murk.analyze import share_detected
    inf = float("inf")
    loss = [0.0, 1.0, 2.0, inf]
    assert share_detected(loss, [0.0, 0.5, 1.0, 1.5, 3.0]).tolist() == [0.75, 0.75, 0.5, 0.5, 0.25]
    assert np.isnan(share_detected([], [0.0])).all()


def test_median_or_inf_and_distinct_resamples():
    from murk.analyze import distinct_resamples, median_or_inf
    inf = float("inf")
    assert median_or_inf([0.0, 1.0, inf, inf]) == 1.0
    assert median_or_inf([0.0, inf, inf]) == inf
    assert distinct_resamples(3) == 10 and distinct_resamples(4) == 35


def test_video_bootstrap_resamples_whole_videos_and_is_seeded():
    from murk.analyze import video_bootstrap
    vids = {"a": [1.0] * 50, "b": [2.0] * 2, "c": [3.0] * 2}
    lo, hi = video_bootstrap(vids, n_boot=500, seed=0)
    assert video_bootstrap(vids, n_boot=500, seed=0) == (lo, hi)
    assert lo == 1.0 and hi in (2.0, 3.0)       # interval stays within per-video values
    same = video_bootstrap({"a": [1.0], "b": [1.0]}, 200, 0)
    assert same == (1.0, 1.0)
    assert np.isnan(video_bootstrap({}, 10, 0)[0])


def test_tertiles_split_into_thirds():
    from murk.analyze import tertile, tertile_edges
    edges = tertile_edges(list(range(1, 10)))
    assert [tertile(v, edges) for v in range(1, 10)] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        tertile_edges([])


def test_rms_contrast_ignores_boxes():
    from murk.analyze import rms_contrast
    img = np.zeros((10, 10))
    img[:, 5:] = 1.0
    assert rms_contrast(img) == pytest.approx(0.5)
    assert rms_contrast(img, [(5, 0, 10, 10)]) == 0.0
    assert rms_contrast(img * 255) == pytest.approx(0.5)
