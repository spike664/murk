"""Draw labelled boxes and detections on an image at display size (gallery and demo app).

Boxes and labels are drawn AFTER resizing, so text stays the same readable size whatever the
crop or image size.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from murk.detect import Detection

GT_RGB = (0, 170, 0)        # labelled box
PRED_RGB = (220, 30, 30)    # detection
LABEL_TEXT_RGB = (255, 255, 255)
PAD_RGB = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45


def _label(img: np.ndarray, text: str, x: int, y: int, colour: tuple,
           placed: list[tuple[int, int, int, int]]) -> None:
    """Text on a filled background, kept inside the image; moved down past labels already
    ``placed`` so that labels of stacked boxes do not overwrite each other."""
    (tw, th), base = cv2.getTextSize(text, FONT, FONT_SCALE, 1)
    h, w = img.shape[:2]
    lh = th + base + 2
    x = int(np.clip(x, 0, max(w - tw - 4, 0)))
    y = int(np.clip(y, lh, h - 1))

    def clash(yy):
        return any(x < px2 and px1 < x + tw + 4 and yy - lh < py2 and py1 < yy
                   for px1, py1, px2, py2 in placed)

    while clash(y) and y + lh < h:
        y += lh
    placed.append((x, y - lh, x + tw + 4, y))
    cv2.rectangle(img, (x, y - lh), (x + tw + 4, y), colour, -1)
    cv2.putText(img, text, (x + 2, y - base), FONT, FONT_SCALE, LABEL_TEXT_RGB, 1, cv2.LINE_AA)


def render(
    image_rgb: np.ndarray,
    detections: Sequence[Detection] = (),
    class_names: Sequence[str] = (),
    conf: float = 0.0,
    gt_boxes: Sequence[Sequence[float]] = (),
    region: tuple[int, int, int, int] | None = None,
    size: tuple[int, int] = (300, 220),
    pad: bool = True,
) -> np.ndarray:
    """Crop ``region`` (x1, y1, x2, y2 px), fit it into ``size`` (width, height), then draw.

    Detections with confidence >= ``conf`` are drawn red with 'class confidence' labels;
    ``gt_boxes`` green. With ``pad`` the result is exactly ``size``, centred on white.
    The input image is not modified.
    """
    h, w = image_rgb.shape[:2]
    c1, r1, c2, r2 = region if region is not None else (0, 0, w, h)
    crop = image_rgb[r1:r2, c1:c2]
    f = min(size[0] / crop.shape[1], size[1] / crop.shape[0])
    out = cv2.resize(crop, (max(round(crop.shape[1] * f), 1), max(round(crop.shape[0] * f), 1)),
                     interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR).copy()

    def tr(x1, y1, x2, y2):
        return (round((x1 - c1) * f), round((y1 - r1) * f), round((x2 - c1) * f),
                round((y2 - r1) * f))

    for b in gt_boxes:
        a = tr(*b)
        cv2.rectangle(out, a[:2], a[2:], GT_RGB, 2)
    shown = [d for d in sorted(detections, key=lambda d: -d.conf) if d.conf >= conf]
    for d in shown:  # all boxes first, then labels on top, so no box line crosses a label
        a = tr(d.x1, d.y1, d.x2, d.y2)
        cv2.rectangle(out, a[:2], a[2:], PRED_RGB, 2)
    placed: list[tuple[int, int, int, int]] = []
    for d in shown:
        a = tr(d.x1, d.y1, d.x2, d.y2)
        name = class_names[d.cls] if d.cls < len(class_names) else str(d.cls)
        _label(out, f"{name} {d.conf:.2f}", a[0], a[1], PRED_RGB, placed)
    if not pad:
        return out
    canvas = np.full((size[1], size[0], 3), PAD_RGB, np.uint8)
    oy, ox = (size[1] - out.shape[0]) // 2, (size[0] - out.shape[1]) // 2
    canvas[oy:oy + out.shape[0], ox:ox + out.shape[1]] = out
    return canvas
