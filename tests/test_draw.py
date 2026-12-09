"""Tests for drawing boxes at display size."""

import numpy as np

from murk.detect import Detection
from murk.draw import GT_RGB, PRED_RGB, render


def test_render_pads_to_size_and_keeps_input():
    img = np.zeros((100, 400, 3), np.uint8)
    before = img.copy()
    out = render(img, size=(300, 220))
    assert out.shape == (220, 300, 3) and out.dtype == np.uint8
    assert np.array_equal(img, before)


def test_render_draws_boxes_and_skips_low_confidence():
    img = np.zeros((200, 200, 3), np.uint8)
    dets = [Detection(20, 20, 80, 80, 0, 0.9), Detection(120, 120, 180, 180, 0, 0.1)]
    out = render(img, dets, ["fish"], conf=0.25, gt_boxes=[(100, 20, 180, 80)],
                 size=(200, 200))
    assert (out == np.array(PRED_RGB, np.uint8)).all(axis=2)[50, 20]   # left edge of det 1
    assert not (out == np.array(PRED_RGB, np.uint8)).all(axis=2)[150, 120]  # det 2 skipped
    assert (out == np.array(GT_RGB, np.uint8)).all(axis=2)[50, 100]    # label box edge


def test_render_crops_region_and_scales_coordinates():
    img = np.zeros((400, 400, 3), np.uint8)
    out = render(img, [Detection(100, 100, 200, 200, 0, 0.9)], ["fish"], conf=0.25,
                 region=(100, 100, 300, 300), size=(100, 100), pad=False)
    assert out.shape == (100, 100, 3)
    red = (out == np.array(PRED_RGB, np.uint8)).all(axis=2)
    assert red[50, 0] and red[50, 50]        # box spans x 0..50 after halving


def test_labels_of_stacked_boxes_do_not_overlap():
    from murk.draw import _label
    img = np.zeros((100, 200, 3), np.uint8)
    placed = []
    _label(img, "fish 0.39", 10, 30, PRED_RGB, placed)
    _label(img, "shrimp 0.40", 10, 30, PRED_RGB, placed)
    (a1, b1, a2, b2), (c1, d1, c2, d2) = placed
    assert d1 >= b2                     # second label starts below the first
