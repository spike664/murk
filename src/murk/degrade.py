"""Simulated murk (per-channel attenuation) and Gaussian blur.

Pipeline: sRGB -> linear, apply murk, linear -> sRGB, apply blur.

Murk, per channel c:  I = J * t_c + B_c * (1 - t_c),  t_c = exp(-k_c * s)

This is a simplification of the Akkaynak & Treibitz (2018) underwater image formation
model with a single global "murk strength" s instead of per-pixel distance. The k_c
values are chosen, not measured. Images follow OpenCV's BGR channel order throughout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

# Standard sRGB transfer-function constants (IEC 61966-2-1).
_SRGB_DECODE_THRESHOLD = 0.04045
_SRGB_ENCODE_THRESHOLD = 0.0031308
_SRGB_LINEAR_SLOPE = 12.92
_SRGB_OFFSET = 0.055
_SRGB_GAMMA = 2.4
_UINT8_MAX = 255.0

# Index of each colour channel in an OpenCV BGR image.
BGR_INDEX = {"blue": 0, "green": 1, "red": 2}


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear light in [0, 1]."""
    x = np.asarray(x, dtype=np.float32)
    low = x / _SRGB_LINEAR_SLOPE
    high = np.power((x + _SRGB_OFFSET) / (1.0 + _SRGB_OFFSET), _SRGB_GAMMA)
    return np.where(x <= _SRGB_DECODE_THRESHOLD, low, high).astype(np.float32)


def linear_to_srgb(y: np.ndarray) -> np.ndarray:
    """Convert linear light in [0, 1] to sRGB values in [0, 1] (clipped)."""
    y = np.clip(np.asarray(y, dtype=np.float32), 0.0, 1.0)
    low = y * _SRGB_LINEAR_SLOPE
    high = (1.0 + _SRGB_OFFSET) * np.power(y, 1.0 / _SRGB_GAMMA) - _SRGB_OFFSET
    return np.where(y <= _SRGB_ENCODE_THRESHOLD, low, high).astype(np.float32)


def _check_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 BGR image, got shape {image.shape}")
    if image.dtype != np.uint8 and not np.issubdtype(image.dtype, np.floating):
        raise TypeError(f"expected uint8 or float image, got {image.dtype}")


def _to_unit_float(image: np.ndarray) -> np.ndarray:
    """Return a new float32 copy of the image scaled to [0, 1]."""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / _UINT8_MAX
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def _from_unit_float(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Convert a [0, 1] float image back to the given dtype."""
    x = np.clip(x, 0.0, 1.0)
    if dtype == np.uint8:
        return np.rint(x * _UINT8_MAX).astype(np.uint8)
    return x.astype(dtype)


def k_bgr_from_rgb(k_rgb: Mapping[str, float]) -> np.ndarray:
    """Turn a {'red','green','blue'} -> k mapping into a BGR-ordered array of shape (3,)."""
    k = np.zeros(3, dtype=np.float32)
    for name, idx in BGR_INDEX.items():
        k[idx] = float(k_rgb[name])
    if np.any(k < 0):
        raise ValueError("attenuation coefficients must be non-negative")
    return k


def water_color(image_bgr: np.ndarray, boxes_xyxy: Sequence[Sequence[float]] = ()) -> np.ndarray:
    """Estimate the water colour B: per-channel median of pixels outside all boxes.

    Computed in linear space and returned in BGR order, shape (3,). Boxes are pixel
    (x1, y1, x2, y2). If the boxes cover the whole frame, the whole frame is used.
    """
    _check_image(image_bgr)
    linear = srgb_to_linear(_to_unit_float(image_bgr))
    h, w = linear.shape[:2]
    mask = np.ones((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes_xyxy:
        c1, r1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        c2, r2 = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        if c2 > c1 and r2 > r1:
            mask[r1:r2, c1:c2] = False
    pixels = linear[mask] if mask.any() else linear.reshape(-1, 3)
    return np.median(pixels, axis=0).astype(np.float32)


def apply_murk(
    linear_bgr: np.ndarray, s: float, k_bgr: np.ndarray, water_bgr: np.ndarray
) -> np.ndarray:
    """Blend a linear BGR image towards the water colour: I = J*t + B*(1-t), t = exp(-k*s)."""
    if s < 0:
        raise ValueError(f"murk strength s must be >= 0, got {s}")
    t = np.exp(-np.asarray(k_bgr, dtype=np.float32) * np.float32(s))
    b = np.asarray(water_bgr, dtype=np.float32)
    return linear_bgr * t + b * (1.0 - t)


def apply_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with standard deviation sigma in pixels; sigma=0 returns a copy."""
    if sigma < 0:
        raise ValueError(f"blur sigma must be >= 0, got {sigma}")
    if sigma == 0:
        return image.copy()
    return cv2.GaussianBlur(
        image, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT_101
    )


def degrade(
    image_bgr: np.ndarray,
    s: float,
    sigma: float,
    water_bgr: np.ndarray,
    k_bgr: np.ndarray,
) -> np.ndarray:
    """Apply murk of strength s then blur of sigma pixels to a BGR image.

    Returns a new image with the same shape and dtype; the input is not modified.
    ``water_bgr`` is the linear-space water colour (see :func:`water_color`) and
    ``k_bgr`` the BGR-ordered attenuation coefficients (see :func:`k_bgr_from_rgb`).
    """
    _check_image(image_bgr)
    linear = srgb_to_linear(_to_unit_float(image_bgr))
    murky = linear_to_srgb(apply_murk(linear, s, k_bgr, water_bgr))
    blurred = apply_blur(murky, sigma)
    return _from_unit_float(blurred, image_bgr.dtype)
