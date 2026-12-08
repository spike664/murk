"""Shared pieces of the Phase 5 runs: labels, per-frame detector calls, CSV helpers.

:class:`FrameSearch` degrades one frame, runs the detector in batches and matches detections
to the labelled objects with the hit rule. Its ``found`` method is what the search in
search.py calls; results are memoised by (s, sigma), so several searches on the same frame
(e.g. bisection and the reference grid) share detector calls.
"""

from __future__ import annotations

import collections
import csv
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

import murk
from murk.data import clip_box, read_aau_csv
from murk.degrade import degrade, water_color
from murk.detect import Detection, match_objects
from murk.experiment import applied_sigma
from murk.search import s_values

BP_FIELDS = ["video", "frame", "object_id", "cls", "x1", "y1", "x2", "y2", "area_px",
             "clean_conf", "sigma", "sigma_applied_px", "outcome", "s_break", "s_found",
             "non_monotonic"]
OBJ_FIELDS = ["video", "frame", "object_id", "cls", "x1", "y1", "x2", "y2", "area_px",
              "clean_found", "clean_conf"]
GT_COLOUR, PRED_COLOUR = (0, 255, 0), (0, 0, 255)


class FrameSearch:
    """Detector calls for one frame: degrade, predict in batches, match to labels."""

    def __init__(self, model, image, gt_boxes, gt_cls, cfg, conf, k_bgr,
                 batch_values: Iterable[float] | None = None):
        ec, dc = cfg["experiment"], cfg["data"]
        self.model, self.image, self.cfg, self.conf, self.k_bgr = model, image, cfg, conf, k_bgr
        self.gt_boxes, self.gt_cls = gt_boxes, gt_cls
        self.water = water_color(image, gt_boxes)
        # s values predicted together in one batch when any of them is first asked for
        self.coarse = set(batch_values) if batch_values is not None else set(
            s_values(cfg["degrade"]["s_max"], cfg["search"]["coarse_step"]).tolist())
        self.scale = lambda sg: applied_sigma(sg, dc["frame_width"], ec["original_width"])
        self.memo: dict[tuple[float, float], tuple[frozenset, list[Detection]]] = {}
        self.images_predicted = 0

    def degraded(self, s: float, sigma: float) -> np.ndarray:
        if s == 0 and sigma == 0:
            return self.image  # the untouched frame, not a re-encoded copy
        return degrade(self.image, s, self.scale(sigma), self.water, self.k_bgr)

    def _predict(self, keys: list[tuple[float, float]]) -> None:
        imgs = [self.degraded(s, sg) for s, sg in keys]
        tc = self.cfg["train"]
        pconf = self.cfg["experiment"]["predict_conf"]
        res = self.model.predict(imgs, imgsz=tc["imgsz"], conf=pconf,
                                 device=tc["device"], verbose=False)
        self.images_predicted += len(imgs)
        mc = self.cfg["match"]
        for key, r in zip(keys, res, strict=True):
            xyxy = r.boxes.xyxy.cpu().numpy()
            dets = [Detection(*xyxy[k], int(r.boxes.cls[k]), float(r.boxes.conf[k]))
                    for k in range(len(xyxy))]
            matched = match_objects(self.gt_boxes, self.gt_cls, dets, self.conf, mc["iou"])
            self.memo[key] = (frozenset(i for i, m in enumerate(matched) if m is not None), dets)

    def found(self, _frame, s: float, sigma: float) -> frozenset:
        key = (s, sigma)
        if key not in self.memo:
            if s in self.coarse:  # the scan asks for every coarse s: predict them in one batch
                todo = [(c, sigma) for c in sorted(self.coarse) if (c, sigma) not in self.memo]
            else:
                todo = [key]
            bs = self.cfg["experiment"]["predict_batch"]
            for i in range(0, len(todo), bs):
                self._predict(todo[i:i + bs])
        return self.memo[key][0]

    def clean_conf(self, obj: int) -> float:
        self.found(None, 0.0, 0.0)
        found, dets = self.memo[(0.0, 0.0)]
        matched = match_objects(self.gt_boxes, self.gt_cls, dets, self.conf,
                                self.cfg["match"]["iou"])
        return dets[matched[obj]].conf if obj in found else float("nan")


def load_gt(cfg) -> dict[str, list]:
    dc = cfg["data"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    gt = collections.defaultdict(list)
    for name in dc["annotation_csvs"]:
        for b in read_aau_csv(root / dc["annotations_dir"] / name):
            box = clip_box(b.x1, b.y1, b.x2, b.y2, dc["frame_width"], dc["frame_height"])
            if box is not None:
                gt[b.frame].append((b.object_id, b.label, box))
    return gt


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: list[str], rows: list[dict], mode: str = "w") -> None:
    new = mode == "w" or not path.exists()
    with open(path, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if np.isnan(x) else f"{x:.4f}"
    return x


def draw_pair(fs: FrameSearch, obj: int, sigma: float, s_found: float, s_break: float,
              out: Path, cfg) -> None:
    """Last-found and first-lost images of one object side by side (crop around the box)."""
    x1, y1, x2, y2 = fs.gt_boxes[obj]
    m = cfg["review"]["crop_margin"]
    H, W = fs.image.shape[:2]
    c1, r1, c2, r2 = (max(int(x1) - m, 0), max(int(y1) - m, 0), min(int(x2) + m, W),
                      min(int(y2) + m, H))
    panels = []
    for s in (round(s_found, 6), round(s_break, 6)):
        fs.found(None, s, sigma)
        img = fs.degraded(s, sigma).copy()
        for d in fs.memo[(s, sigma)][1]:
            if d.conf >= fs.conf:
                cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), PRED_COLOUR, 1)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GT_COLOUR, 1)
        crop = img[r1:r2, c1:c2]
        cv2.putText(crop, f"s={s:.2f} sigma={sigma:g}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(crop)
    cv2.imwrite(str(out), np.hstack(panels))
