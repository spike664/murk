"""Phase 6: why objects count as lost at their breaking point (main run).

For every 'break' row of results/breaking_points.csv the frame is degraded at s_break and the
detector rerun. The loss is classified (src/murk/detect.py loss_reason):
  taken_by_another_object  a matching same-class box went to a neighbouring object
  box_off_target           a same-class box with analysis.loss_min_iou <= IoU < match.iou
                           (counted here even if another-class box also overlaps it)
  wrong_class              no such same-class box, but another class overlaps with IoU >= match.iou
  no_detection_nearby      nothing of note overlaps it
Each row also records the best same-class and other-class IoU.
Also checks that each object is indeed not hit at s_break (reproducibility).

Writes results/loss_reasons.csv and results/loss_reasons.md.
Usage: python scripts/17_loss_reasons.py
"""

from __future__ import annotations

import collections
import csv

import cv2
import numpy as np
from ultralytics import YOLO

import murk
from murk.analyze import class_eligibility
from murk.degrade import k_bgr_from_rgb
from murk.detect import (
    LOSS_BOX_OFF,
    LOSS_TAKEN,
    LOSS_VANISHED,
    LOSS_WRONG_CLASS,
    best_ious,
    iou_matrix,
    loss_reason,
)
from murk.pipeline import FrameSearch, load_gt, read_csv
from murk.search import DetectionCache, search_frame

REASONS = (LOSS_WRONG_CLASS, LOSS_BOX_OFF, LOSS_TAKEN, LOSS_VANISHED)


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    res = root / cfg["paths"]["results"]
    classes, mc, rc = cfg["data"]["class_names"], cfg["match"], cfg["report"]
    bp = [r for r in read_csv(res / "breaking_points.csv") if r["outcome"] == "break"]
    clean = read_csv(res / "clean_objects.csv")
    elig = class_eligibility([(o["cls"], o["video"], int(o["object_id"])) for o in clean
                              if int(o["clean_found"])], classes, rc["min_found_objects"],
                             rc["min_videos"])
    gt = load_gt(cfg)
    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    k_bgr = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    by_frame = collections.defaultdict(list)
    for r in bp:
        by_frame[r["frame"]].append(r)
    out, still_hit = [], 0
    for n, (frame, rows) in enumerate(sorted(by_frame.items()), 1):
        objs = gt[frame]
        boxes = np.array([o[2] for o in objs], dtype=np.float64)
        cls_ids = [classes.index(o[1]) for o in objs]
        image = cv2.imread(str(root / cfg["paths"]["processed"] / "images" / frame))
        fs = FrameSearch(model, image, boxes, cls_ids, cfg, mc["conf"], k_bgr, batch_values=())
        for r in rows:
            idx = next(i for i, o in enumerate(objs)
                       if str(o[0]) == r["object_id"] and f"{o[2][0]:.4f}" == r["x1"])
            s, sg = float(r["s_break"]), float(r["sigma"])
            fs.found(None, s, sg)
            reason = loss_reason(boxes, cls_ids, idx, fs.memo[(s, sg)][1], mc["conf"], mc["iou"],
                                 cfg["analysis"]["loss_min_iou"])
            if reason is None:
                still_hit += 1
            same_iou, other_iou = best_ious(boxes, cls_ids, idx, fs.memo[(s, sg)][1], mc["conf"])
            as_class = ""
            if reason == LOSS_WRONG_CLASS:  # class of the best-overlapping other-class box
                dets = [d for d in fs.memo[(s, sg)][1]
                        if d.conf >= mc["conf"] and d.cls != cls_ids[idx]]
                iou = iou_matrix(boxes[idx:idx + 1], np.array([[d.x1, d.y1, d.x2, d.y2]
                                                               for d in dets]))[0]
                as_class = classes[dets[int(np.argmax(iou))].cls]
            out.append({"frame": frame, "video": r["video"], "object_id": r["object_id"],
                        "cls": r["cls"], "sigma": r["sigma"], "s_break": r["s_break"],
                        "reason": reason or "still_hit", "as_class": as_class,
                        "best_same_iou": f"{same_iou:.3f}", "best_other_iou": f"{other_iou:.3f}"})
        if n % 50 == 0:
            print(f"[{n}/{len(by_frame)}] frames", flush=True)
    with open(res / "loss_reasons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    sigmas = sorted({float(r["sigma"]) for r in out})
    md = ["# Why objects count as lost at their breaking point (main run, 'break' rows)", "",
          f"Each object was re-detected at its s_break. Hit rule: right class, confidence >= "
          f"{mc['conf']}, IoU >= {mc['iou']}. 'box off target' = only a same-class box with "
          f"IoU {cfg['analysis']['loss_min_iou']}-{mc['iou']}. lost_at_zero and survives_max rows "
          "are not included.", "",
          f"Reproducibility: {len(out) - still_hit} of {len(out)} objects are again not hit at "
          f"their stored s_break ({still_hit} hit).", "",
          "| class | animals | videos | sigma | breaks | wrong class | box off target | "
          "taken by another object | no detection nearby |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = [c for c in classes if elig[c].eligible] + ["all classes pooled (dominated by "
                                                         "small_fish)"]
    for g in groups:
        rows_g = [r for r in out if r["cls"] == g or g.startswith("all classes")]
        animals = len({(r["video"], r["object_id"]) for r in rows_g})
        videos = len({r["video"] for r in rows_g})
        for sg in sigmas + [None]:
            rs = [r for r in rows_g if sg is None or float(r["sigma"]) == sg]
            if not rs:
                continue
            c = collections.Counter(r["reason"] for r in rs)
            md.append(f"| {g} | {animals} | {videos} | {'all' if sg is None else f'{sg:g}'} | "
                      f"{len(rs)} | " + " | ".join(f"{c[x] / len(rs):.0%}" for x in REASONS)
                      + " |")
    both = [r for r in out if r["reason"] == LOSS_BOX_OFF
            and float(r["best_other_iou"]) >= mc["iou"]]
    md += ["", f"Box off target includes {len(both)} losses (by class: "
           + (", ".join(f"{k} {v}" for k, v in collections.Counter(r['cls'] for r in both)
                        .most_common()) or "none")
           + f") where another-class box also overlaps with IoU >= {mc['iou']}; they count as "
           "box off target because the right-class box is there but falls just short. "
           "`loss_reasons.csv` lists both IoUs per loss.", "",
           "Wrong class: which class the overlapping box was given", ""]
    for g in groups[:-1]:
        c = collections.Counter(r["as_class"] for r in out
                                if r["cls"] == g and r["reason"] == LOSS_WRONG_CLASS)
        md.append(f"- {g}: " + (", ".join(f"{k} {v}" for k, v in c.most_common()) or "none"))
    # objects hit again: rerun the batched search exactly as the main run did
    stored = {(r["frame"], r["object_id"], r["sigma"]): r for r in bp}
    reproduced = 0
    for r in [x for x in out if x["reason"] == "still_hit"]:
        objs = gt[r["frame"]]
        boxes = np.array([o[2] for o in objs], dtype=np.float64)
        cls_ids = [classes.index(o[1]) for o in objs]
        image = cv2.imread(str(root / cfg["paths"]["processed"] / "images" / r["frame"]))
        fs = FrameSearch(model, image, boxes, cls_ids, cfg, mc["conf"], k_bgr)
        cache = DetectionCache(fs.found)
        found = sorted(cache(r["frame"], 0.0, 0.0))
        idx = next(i for i, o in enumerate(objs)
                   if str(o[0]) == r["object_id"] and f"{o[2][0]:.4f}" == stored[
                       (r["frame"], r["object_id"], r["sigma"])]["x1"])
        rr = next(x for x in search_frame(cache, r["frame"], found, float(r["sigma"]),
                                          cfg["degrade"]["s_max"], cfg["search"]["coarse_step"],
                                          cfg["search"]["tolerance"]) if x.object_id == idx)
        reproduced += f"{rr.s_break:.4f}" == r["s_break"] if rr.s_break is not None else 0
    md += ["", f"The {still_hit} objects hit again here were predicted one image at a time; the "
           "main run predicted in batches. Rerunning the batched search as in the main run "
           f"reproduces the stored s_break for {reproduced} of {still_hit}: batch size changes "
           "the GPU's numbers slightly, which flips detections sitting right at a threshold."]
    (res / "loss_reasons.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
