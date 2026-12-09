"""Tests for the demo logic (no Streamlit, dataset or GPU needed)."""

import cv2
import numpy as np
import pytest

from murk import load_config
from murk.degrade import apply_blur, k_bgr_from_rgb, water_color
from murk.demo import (
    count_hits,
    decode_upload,
    degrade_image,
    failure_grid,
    list_test_frames,
    missing_inputs,
    resolve_device,
)
from murk.detect import Detection

K = k_bgr_from_rgb({"red": 1.0, "green": 0.7, "blue": 0.6})


def _img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (54, 96, 3), dtype=np.uint8)


def test_degrade_image_zero_is_identity():
    img = _img()
    out = degrade_image(img, 0.0, 0.0, K, [], 1920)
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1
    assert out.shape == img.shape and out.dtype == img.dtype


def test_degrade_image_scales_sigma_to_image_width():
    img = _img()                                   # 96 px wide -> sigma * 96 / 1920
    out = degrade_image(img, 0.0, 8.0, K, [], 1920)
    ref = apply_blur(img.astype(np.float32) / 255, 8.0 * 96 / 1920)
    assert np.abs(out.astype(float) - np.clip(np.round(ref * 255), 0, 255)).max() <= 1


def test_degrade_image_uses_water_outside_boxes():
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, :20] = 200                              # box covers the bright half
    out = degrade_image(img, 50.0, 0.0, K, [(0, 0, 20, 40)], 1920)
    water = water_color(img, [(0, 0, 20, 40)])
    assert np.allclose(water, 0.0)
    assert out.max() <= 1                          # everything pulled to the dark water colour


def test_decode_upload_handles_bad_bytes_and_shrinks():
    assert decode_upload(b"not an image", 1920) is None
    ok, buf = cv2.imencode(".png", np.zeros((100, 400, 3), np.uint8))
    out = decode_upload(buf.tobytes(), 200)
    assert out.shape == (50, 200, 3)


def test_count_hits_uses_hit_rule():
    boxes = [(0, 0, 10, 10), (20, 20, 30, 30)]
    dets = [Detection(0, 0, 10, 10, 0, 0.9), Detection(20, 20, 30, 30, 1, 0.9)]
    assert count_hits(boxes, [0, 0], dets, 0.25, 0.5) == 1
    assert count_hits([], [], dets, 0.25, 0.5) == 0


def test_failure_grid_matches_shares():
    rows = [{"cls": "fish", "sigma": "0.0000", "outcome": "break", "s_break": "1.0000"},
            {"cls": "fish", "sigma": "0.0000", "outcome": "survives_max", "s_break": ""},
            {"cls": "crab", "sigma": "0.0000", "outcome": "lost_at_zero", "s_break": ""}]
    g = failure_grid(rows, {"fish"}, [0.0, 8.0], [0.0, 1.0, 2.0])
    assert g[0].tolist() == [1.0, 0.5, 0.5] and np.isnan(g[1]).all()
    assert failure_grid(rows, {"starfish"}, [0.0], [0.0]) is None


def test_missing_inputs_and_frames_in_empty_project(tmp_path):
    cfg = load_config()
    missing = missing_inputs(tmp_path, cfg)
    assert set(missing) == {"weights", "results", "test_frames"}
    assert list_test_frames(tmp_path, cfg) == []


def test_test_frames_lists_existing_images(tmp_path):
    cfg = load_config()
    split = tmp_path / cfg["paths"]["processed"] / "splits"
    images = tmp_path / cfg["paths"]["processed"] / "images"
    split.mkdir(parents=True)
    images.mkdir(parents=True)
    (images / "v-0001.png").write_bytes(b"x")
    (split / "test.txt").write_text(f"{images / 'v-0001.png'}\n{images / 'v-0002.png'}\n")
    assert list_test_frames(tmp_path, cfg) == ["v-0001.png"]


@pytest.mark.parametrize("setting", ["cpu", 0])
def test_resolve_device_passes_explicit_values(setting):
    assert resolve_device(setting) == setting
