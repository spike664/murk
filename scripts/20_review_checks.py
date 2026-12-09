"""Phase 8: checks behind docs/REVIEW.md, run on the real data (needs data/processed and
weights/best.pt). Prints one PASS/FAIL line per check; exit code 1 if any check fails.

Usage: python scripts/20_review_checks.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import murk
from murk.data import parse_frame_name, yolo_to_xyxy
from murk.degrade import k_bgr_from_rgb
from murk.demo import predict, resolve_device
from murk.detect import iou_matrix
from murk.pipeline import load_gt, read_csv

FAILED = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILED.append(name)


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    proc = root / cfg["paths"]["processed"]
    res = root / cfg["paths"]["results"]
    dc = cfg["data"]
    classes = dc["class_names"]

    # ---- 1. leakage: splits are disjoint by video and match the recorded video lists
    frames = {s: (proc / "splits" / f"{s}.txt").read_text().split() for s in
              ("train", "val", "test")}
    vids = {s: {parse_frame_name(Path(f).name)[0] for f in fs} for s, fs in frames.items()}
    overlap = [(a, b) for a in vids for b in vids if a < b and vids[a] & vids[b]]
    check("split videos disjoint", not overlap,
          f"train {len(vids['train'])}, val {len(vids['val'])}, test {len(vids['test'])} "
          f"videos; overlapping pairs: {overlap or 'none'}")
    listed = {s: set((res / "splits" / f"{s}_videos.txt").read_text().split()) for s in vids}
    check("split frames match results/splits video lists", listed == vids,
          "frame lists and video lists agree" if listed == vids else "they differ")
    bp_videos = {r["video"] for r in read_csv(res / "breaking_points.csv")}
    check("breaking points use test videos only", bp_videos <= vids["test"],
          f"{len(bp_videos)} videos, all in test" if bp_videos <= vids["test"]
          else f"non-test: {sorted(bp_videos - vids['test'])}")
    args = (root / "runs" / cfg["train"]["name"] / "args.yaml")
    a = args.read_text() if args.exists() else ""
    check("training validated on val", "split: val" in a,
          "runs/.../args.yaml has split: val" if a else "args.yaml missing")

    # ---- 2. off-by-one frame numbers: label frames exist as images, indices start at 1
    gt = load_gt(cfg)
    images = {p.name for p in (proc / "images").iterdir()}
    missing = [f for f in gt if f not in images]
    first = collections.defaultdict(lambda: 10**9)
    for n in images:
        v, i = parse_frame_name(n)
        first[v] = min(first[v], i)
    check("labelled frames exist as extracted images", not missing,
          f"{len(gt)} labelled frames, {len(missing)} without an image")
    check("frame numbering starts at 1 in every video", set(first.values()) == {1},
          f"first index per video: {sorted(set(first.values()))}")

    # ---- 3. coordinates: YOLO labels round-trip to the clipped CSV boxes; image size
    worst, n_boxes, count_mismatch = 0.0, 0, 0
    w, h = dc["frame_width"], dc["frame_height"]
    for name, objs in gt.items():
        lab = proc / "labels" / (Path(name).stem + ".txt")
        lines = lab.read_text().split("\n") if lab.exists() else []
        boxes = [(int(c), yolo_to_xyxy(*map(float, r), w, h)) for c, *r in
                 (ln.split() for ln in lines if ln.strip())]
        want = [(classes.index(lbl), tuple(b)) for _, lbl, b in objs]
        if sorted(c for c, _ in want) != sorted(c for c, _ in boxes):
            count_mismatch += 1
            continue
        # pair each CSV box with the nearest label box of its class (sorting by coordinates
        # mispairs boxes at x = 0, which round to -0.0002 in the label file)
        for c, bw in want:
            worst = max(worst, min(float(np.abs(np.subtract(bw, bg)).max())
                                   for cg, bg in boxes if cg == c))
            n_boxes += 1
    check("YOLO labels = clipped CSV boxes", count_mismatch == 0 and worst < 0.01,
          f"{n_boxes} boxes, max difference {worst:.5f} px, {count_mismatch} frames differ "
          "in count or class")
    sizes = collections.Counter(Image.open(proc / "images" / n).size for n in sorted(images))
    check("all frames are 960x540", set(sizes) == {(w, h)}, f"sizes: {dict(sizes)}")

    # ---- 4. IoU against torchvision's implementation
    import torch
    from torchvision.ops import box_iou
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 900, (400, 2))
    b = np.hstack([xy, xy + rng.uniform(1, 200, (400, 2))])
    ours = iou_matrix(b[:200], b[200:])
    ref = box_iou(torch.tensor(b[:200]), torch.tensor(b[200:])).numpy()
    check("IoU equals torchvision box_iou", np.allclose(ours, ref, atol=1e-9),
          f"max difference {np.abs(ours - ref).max():.2e} over 40,000 pairs")

    # ---- 5. colour channel order
    k = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    check("k_c in BGR order", list(k) == [cfg["degrade"]["k_rgb"][c] for c in
                                          ("blue", "green", "red")], f"k_bgr = {list(k)}")
    weights = root / cfg["paths"]["weights"] / "best.pt"
    test_img = next(f for f in sorted(gt) if f in {Path(x).name for x in frames["test"]}
                    and len(gt[f]) >= 3)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    dev = resolve_device(cfg["demo"]["device"])
    path = proc / "images" / test_img
    bgr = cv2.imread(str(path))
    kw = dict(imgsz=cfg["train"]["imgsz"], conf=cfg["experiment"]["predict_conf"], device=dev)
    from_path = model.predict(str(path), verbose=False, **kw)[0].boxes
    as_bgr = predict(model, bgr, **kw)
    as_rgb = predict(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), **kw)
    p_xy = from_path.xyxy.cpu().numpy()
    same = len(as_bgr) == len(p_xy) and all(
        np.allclose([d.x1, d.y1, d.x2, d.y2], p_xy[i], atol=1e-3) for i, d in enumerate(as_bgr))
    check("detector gets BGR arrays like it gets files", same,
          f"{test_img}: file {len(p_xy)} detections, BGR array {len(as_bgr)} (identical boxes: "
          f"{same}); a wrongly RGB array gives {len(as_rgb)}")

    print("\nALL PASS" if not FAILED else f"\nFAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
