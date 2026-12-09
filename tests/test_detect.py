"""Tests for murk.detect matching (no detector, dataset or GPU needed)."""

import numpy as np
import pytest

from murk.detect import Detection, iou_matrix, match_objects

CONF, IOU = 0.25, 0.5


def test_iou_known_values() -> None:
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 5, 10]])
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0, 0.5]])


def test_iou_degenerate_and_empty() -> None:
    assert iou_matrix(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).shape == (0, 1)
    assert iou_matrix(np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]]))[0, 0] == 0.0


def test_hit_requires_class_conf_and_iou() -> None:
    gt = np.array([[0, 0, 10, 10]])
    assert match_objects(gt, [2], [Detection(0, 0, 10, 10, 2, 0.9)], CONF, IOU) == [0]
    assert match_objects(gt, [2], [Detection(0, 0, 10, 10, 1, 0.9)], CONF, IOU) == [None]
    assert match_objects(gt, [2], [Detection(0, 0, 10, 10, 2, 0.2)], CONF, IOU) == [None]
    assert match_objects(gt, [2], [Detection(6, 0, 16, 10, 2, 0.9)], CONF, IOU) == [None]


def test_iou_threshold_is_inclusive() -> None:
    gt = np.array([[0, 0, 10, 10]])
    assert match_objects(gt, [0], [Detection(0, 0, 5, 10, 0, 0.9)], CONF, IOU) == [0]


def test_class_agnostic_mode() -> None:
    gt = np.array([[0, 0, 10, 10]])
    det = [Detection(0, 0, 10, 10, 1, 0.9)]
    assert match_objects(gt, [2], det, CONF, IOU, class_aware=False) == [0]


def test_one_detection_matches_at_most_one_object() -> None:
    gt = np.array([[0, 0, 10, 10], [1, 0, 11, 10]])  # two overlapping objects
    det = [Detection(0, 0, 10, 10, 0, 0.9)]
    res = match_objects(gt, [0, 0], det, CONF, IOU)
    assert res.count(0) == 1 and res[0] == 0  # the better-overlapping object wins


def test_two_detections_two_objects() -> None:
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    det = [Detection(20, 0, 30, 10, 0, 0.5), Detection(0, 0, 10, 10, 0, 0.8)]
    assert match_objects(gt, [0, 0], det, CONF, IOU) == [1, 0]


@pytest.mark.parametrize("n_gt", [0, 1])
def test_no_detections_or_no_objects(n_gt: int) -> None:
    gt = np.array([[0, 0, 10, 10]])[:n_gt]
    assert match_objects(gt, [0] * n_gt, [], CONF, IOU) == [None] * n_gt


def test_loss_reason_categories():
    from murk.detect import (
        LOSS_BOX_OFF,
        LOSS_TAKEN,
        LOSS_VANISHED,
        LOSS_WRONG_CLASS,
        Detection,
        loss_reason,
    )
    gt = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=float)
    hit = [Detection(0, 0, 10, 10, 0, 0.9)]
    assert loss_reason(gt, [0, 1], 0, hit, 0.25, 0.5, 0.1) is None
    assert loss_reason(gt, [0, 0], 1, hit, 0.25, 0.5, 0.1) == LOSS_TAKEN
    assert loss_reason(gt, [0, 1], 0, [Detection(0, 0, 10, 10, 1, 0.9)], 0.25, 0.5, 0.1) \
        == LOSS_WRONG_CLASS
    assert loss_reason(gt, [0, 1], 0, [Detection(0, 0, 10, 3, 0, 0.9)], 0.25, 0.5, 0.1) \
        == LOSS_BOX_OFF
    assert loss_reason(gt, [0, 1], 0, [Detection(50, 50, 60, 60, 0, 0.9)], 0.25, 0.5, 0.1) \
        == LOSS_VANISHED
    assert loss_reason(gt, [0, 1], 0, [Detection(0, 0, 10, 10, 1, 0.2)], 0.25, 0.5, 0.1) \
        == LOSS_VANISHED


def test_loss_reason_same_class_near_miss_beats_wrong_class():
    """A same-class box just under the IoU threshold is a box-off loss even when an
    other-class box overlaps more (the gallery's flicker case)."""
    from murk.detect import LOSS_BOX_OFF, Detection, best_ious, loss_reason
    gt = np.array([[0, 0, 10, 10]], dtype=float)
    dets = [Detection(0, 0, 10, 4.9, 0, 0.26), Detection(0, 0, 10, 6, 1, 0.4)]
    assert loss_reason(gt, [0], 0, dets, 0.25, 0.5, 0.1) == LOSS_BOX_OFF
    same, other = best_ious(gt, [0], 0, dets, 0.25)
    assert same == pytest.approx(0.49) and other == pytest.approx(0.6)
    assert best_ious(gt, [0], 0, [], 0.25) == (0.0, 0.0)
