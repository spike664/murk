"""Tests for murk.degrade (no dataset or GPU needed)."""

import numpy as np
import pytest

import murk
from murk.degrade import (
    apply_blur,
    degrade,
    k_bgr_from_rgb,
    linear_to_srgb,
    srgb_to_linear,
    water_color,
)

CFG = murk.load_config()
K_BGR = k_bgr_from_rgb(CFG["degrade"]["k_rgb"])


@pytest.fixture
def image() -> np.ndarray:
    rng = np.random.default_rng(CFG["seed"])
    return rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)


@pytest.fixture
def water(image: np.ndarray) -> np.ndarray:
    return water_color(image, [(10, 10, 30, 30)])


def test_srgb_roundtrip() -> None:
    x = np.linspace(0, 1, 1001, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def test_identity_at_zero(image: np.ndarray, water: np.ndarray) -> None:
    out = degrade(image, s=0.0, sigma=0.0, water_bgr=water, k_bgr=K_BGR)
    assert np.abs(out.astype(int) - image.astype(int)).max() <= 1


def test_identity_at_zero_float(image: np.ndarray, water: np.ndarray) -> None:
    img = image.astype(np.float32) / 255
    out = degrade(img, s=0.0, sigma=0.0, water_bgr=water, k_bgr=K_BGR)
    assert np.allclose(out, img, atol=1e-5)


def test_large_s_approaches_water(image: np.ndarray, water: np.ndarray) -> None:
    out = degrade(image, s=100.0, sigma=0.0, water_bgr=water, k_bgr=K_BGR)
    expected = np.rint(linear_to_srgb(water) * 255)
    assert np.abs(out.reshape(-1, 3) - expected).max() <= 1


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_shape_and_dtype_kept(image: np.ndarray, water: np.ndarray, dtype: type) -> None:
    img = image if dtype == np.uint8 else (image / 255).astype(dtype)
    out = degrade(img, s=1.2, sigma=3.0, water_bgr=water, k_bgr=K_BGR)
    assert out.shape == img.shape
    assert out.dtype == img.dtype


def test_input_not_modified(image: np.ndarray, water: np.ndarray) -> None:
    before = image.copy()
    degrade(image, s=2.0, sigma=4.0, water_bgr=water, k_bgr=K_BGR)
    assert np.array_equal(image, before)


def test_more_murk_moves_towards_water(image: np.ndarray, water: np.ndarray) -> None:
    target = linear_to_srgb(water) * 255
    distances = []
    for s in [0.0, 0.5, 1.0, 2.0, 3.0]:
        out = degrade(image, s=s, sigma=0.0, water_bgr=water, k_bgr=K_BGR).astype(np.float32)
        distances.append(np.abs(out - target).mean())
    assert all(a > b for a, b in zip(distances, distances[1:], strict=False))


def test_bgr_channel_order() -> None:
    # Mid-grey image, black water: each channel fades by exp(-k*s) in linear space.
    # Red (BGR index 2) has the largest k, so it must end up darkest; blue (index 0) brightest.
    img = np.full((8, 8, 3), 200, dtype=np.uint8)
    out = degrade(img, s=1.5, sigma=0.0, water_bgr=np.zeros(3, np.float32), k_bgr=K_BGR)
    b, g, r = out[0, 0].astype(int)
    assert r < g < b
    assert K_BGR[2] == CFG["degrade"]["k_rgb"]["red"]
    assert K_BGR[0] == CFG["degrade"]["k_rgb"]["blue"]


def test_water_color_ignores_boxes_and_is_bgr() -> None:
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:, :] = (255, 0, 0)  # pure blue background in BGR
    img[5:15, 5:15] = (0, 0, 255)  # red object inside the box
    b = water_color(img, [(5, 5, 15, 15)])
    assert np.allclose(b, [1.0, 0.0, 0.0], atol=1e-6)


def test_water_color_falls_back_when_boxes_cover_frame() -> None:
    img = np.full((10, 10, 3), 128, dtype=np.uint8)
    b = water_color(img, [(0, 0, 10, 10)])
    assert np.allclose(b, srgb_to_linear(np.full(3, 128 / 255)), atol=1e-6)


def test_blur_smooths_and_zero_is_identity(image: np.ndarray) -> None:
    img = image.astype(np.float32)
    assert np.array_equal(apply_blur(img, 0.0), img)
    assert apply_blur(img, 2.0).std() < img.std()


@pytest.mark.parametrize("s, sigma", [(-0.1, 0.0), (0.0, -1.0)])
def test_negative_parameters_rejected(
    image: np.ndarray, water: np.ndarray, s: float, sigma: float
) -> None:
    with pytest.raises(ValueError):
        degrade(image, s=s, sigma=sigma, water_bgr=water, k_bgr=K_BGR)
