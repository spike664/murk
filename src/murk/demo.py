"""Logic behind the Streamlit demo (app.py), kept free of Streamlit so it can be tested.

Blur sigma is given at the original 1920x1080 video size, as everywhere in Murk; it is
scaled to the width of the image being degraded (half for the 960 px test frames).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from murk.analyze import loss_s, share_detected
from murk.degrade import degrade, water_color
from murk.detect import Detection, match_objects
from murk.experiment import applied_sigma


def resolve_device(setting) -> str | int:
    """'auto' -> 0 if a CUDA GPU is available, else 'cpu'; other values pass through."""
    if setting != "auto":
        return setting
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def missing_inputs(root: Path, cfg: dict) -> dict[str, str]:
    """What the demo needs but cannot find, with what to run. Empty dict = all present."""
    p = cfg["paths"]
    need = {
        "weights": (root / p["weights"] / "best.pt",
                    "No detector weights at weights/best.pt: train with scripts/09_train.py. "
                    "Images are still degraded, but without detections."),
        "results": (root / p["results"] / "breaking_points.csv",
                    "No breaking-point results at results/breaking_points.csv: run "
                    "scripts/12_breaking_points.py. The failure map is hidden."),
        "test_frames": (root / p["processed"] / "splits" / "test.txt",
                        "No test split at data/processed/splits/test.txt: run scripts/02 and "
                        "scripts/06 (needs the dataset). You can still upload an image."),
    }
    return {k: msg for k, (path, msg) in need.items() if not path.exists()}


def list_test_frames(root: Path, cfg: dict) -> list[str]:
    """Test-split frame names whose image file exists, in split order."""
    split = root / cfg["paths"]["processed"] / "splits" / "test.txt"
    if not split.exists():
        return []
    names = [Path(x).name for x in split.read_text().split()]
    images = root / cfg["paths"]["processed"] / "images"
    return [n for n in names if (images / n).exists()]


def decode_upload(data: bytes, max_side: int) -> np.ndarray | None:
    """Decode uploaded bytes to a BGR uint8 image, shrunk to ``max_side``; None if not an image."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    h, w = arr.shape[:2]
    f = max_side / max(h, w)
    if f < 1:
        arr = cv2.resize(arr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    return arr


def degrade_image(
    image_bgr: np.ndarray,
    s: float,
    sigma_original: float,
    k_bgr: np.ndarray,
    boxes: Sequence[Sequence[float]],
    original_width: int,
) -> np.ndarray:
    """Murk then blur, as in the experiments. Water colour comes from pixels outside the
    labelled boxes (whole image if there are none); sigma is scaled to the image width."""
    water = water_color(image_bgr, boxes)
    sigma = applied_sigma(sigma_original, image_bgr.shape[1], original_width)
    return degrade(image_bgr, s, sigma, water, k_bgr)


def predict(model, image_bgr: np.ndarray, imgsz: int, conf: float, device) -> list[Detection]:
    """Run the detector on one BGR image."""
    r = model.predict(image_bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy()
    return [Detection(*xyxy[k], int(r.boxes.cls[k]), float(r.boxes.conf[k]))
            for k in range(len(xyxy))]


def count_hits(boxes, cls_ids, dets: Sequence[Detection], conf: float, iou: float) -> int:
    """Labelled objects hit by the hit rule."""
    if not len(boxes):
        return 0
    return sum(m is not None for m in match_objects(np.asarray(boxes), cls_ids, dets, conf, iou))


def failure_grid(
    rows: Sequence[dict], classes: set[str], sigmas: Sequence[float], s_grid: Sequence[float]
) -> np.ndarray | None:
    """Share still detected, shape (len(sigmas), len(s_grid)), from breaking_points rows of the
    given classes. None if there are no rows for them."""
    by_sigma: dict[float, list[float]] = {float(sg): [] for sg in sigmas}
    for r in rows:
        sg = float(r["sigma"])
        if r["cls"] in classes and sg in by_sigma:
            by_sigma[sg].append(loss_s(r["outcome"], r["s_break"] or None))
    if not any(by_sigma.values()):
        return None
    return np.array([share_detected(by_sigma[float(sg)], s_grid) for sg in sigmas])
