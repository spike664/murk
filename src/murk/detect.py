"""Detector wrapper and detection-to-object matching.

Hit rule (README Phase 5): right class, confidence >= threshold, IoU >= threshold,
and one detection matched to at most one object.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One predicted box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    cls: int
    conf: float


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N, 4) and b (M, 4), both (x1, y1, x2, y2)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_objects(
    gt_boxes: np.ndarray,
    gt_classes: Sequence[int],
    detections: Sequence[Detection],
    conf_threshold: float,
    iou_threshold: float,
    class_aware: bool = True,
) -> list[int | None]:
    """Match ground-truth objects to detections one-to-one.

    Detections below ``conf_threshold`` are ignored. Candidate pairs (IoU >= threshold and,
    if ``class_aware``, same class) are taken greedily from highest IoU down, so each object
    and each detection is used at most once. Returns, per object, the index of its matched
    detection in ``detections`` or None if the object was missed.
    """
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    keep = [i for i, d in enumerate(detections) if d.conf >= conf_threshold]
    result: list[int | None] = [None] * len(gt)
    if not keep or not len(gt):
        return result
    det = np.array([[detections[i].x1, detections[i].y1, detections[i].x2, detections[i].y2]
                    for i in keep])
    iou = iou_matrix(gt, det)
    if class_aware:
        same = np.array(gt_classes)[:, None] == np.array([detections[i].cls for i in keep])[None]
        iou = np.where(same, iou, 0.0)
    pairs = np.argwhere(iou >= iou_threshold)
    order = np.argsort(-iou[pairs[:, 0], pairs[:, 1]], kind="stable")
    used_det: set[int] = set()
    for g, d in pairs[order]:
        if result[g] is None and d not in used_det:
            result[g] = keep[d]
            used_det.add(d)
    return result


LOSS_TAKEN = "taken_by_another_object"
LOSS_WRONG_CLASS = "wrong_class"
LOSS_BOX_OFF = "box_off_target"
LOSS_VANISHED = "no_detection_nearby"


def best_ious(
    gt_boxes: np.ndarray,
    gt_classes: Sequence[int],
    obj: int,
    detections: Sequence[Detection],
    conf_threshold: float,
) -> tuple[float, float]:
    """(best IoU with a same-class detection, best IoU with another-class detection) for one
    object, over detections with confidence >= threshold; 0.0 when there are none."""
    dets = [d for d in detections if d.conf >= conf_threshold]
    if not dets:
        return 0.0, 0.0
    iou = iou_matrix(np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)[obj:obj + 1],
                     np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets]))[0]
    same = np.array([d.cls == gt_classes[obj] for d in dets])
    return (float(iou[same].max()) if same.any() else 0.0,
            float(iou[~same].max()) if (~same).any() else 0.0)


def loss_reason(
    gt_boxes: np.ndarray,
    gt_classes: Sequence[int],
    obj: int,
    detections: Sequence[Detection],
    conf_threshold: float,
    iou_threshold: float,
    min_iou: float,
) -> str | None:
    """Why object ``obj`` is not hit; None if it is hit.

    In order: a same-class detection overlaps it enough but was matched to another object;
    a same-class detection overlaps it only partly (min_iou <= IoU < iou_threshold), even if
    another-class box also overlaps it; a detection of another class overlaps it enough;
    otherwise nothing is nearby.
    """
    matched = match_objects(gt_boxes, gt_classes, detections, conf_threshold, iou_threshold)
    if matched[obj] is not None:
        return None
    same, other = best_ious(gt_boxes, gt_classes, obj, detections, conf_threshold)
    if same >= iou_threshold:
        return LOSS_TAKEN
    if same >= min_iou:
        return LOSS_BOX_OFF
    if other >= iou_threshold:
        return LOSS_WRONG_CLASS
    return LOSS_VANISHED
