"""Phase 6: rough real-water check (NOT a validation of the simulator).

Untouched test frames with labelled objects are split into thirds by background RMS contrast
(standard deviation of grey levels outside all labelled boxes; low contrast ~ murkier-looking
water). Detection recall (hit rule) is compared between the thirds, per class and pooled.
Other things differ between videos (animals, camera position, light, time), and the thirds
are made of largely different videos, so this can only hint whether real low-contrast water
behaves in the same direction as the simulator.

Writes results/contrast_check.md, results/contrast_frames.csv, results/figures/contrast_check.png
Usage: python scripts/18_contrast_check.py
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt
from ultralytics import YOLO

import murk
from murk import plot
from murk.analyze import class_eligibility, rms_contrast, tertile, tertile_edges
from murk.data import parse_frame_name
from murk.detect import Detection, match_objects
from murk.pipeline import load_gt, read_csv

THIRDS = ("low contrast", "middle", "high contrast")


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    res = root / cfg["paths"]["results"]
    classes, mc, rc, ec = (cfg["data"]["class_names"], cfg["match"], cfg["report"],
                           cfg["experiment"])
    gt = load_gt(cfg)
    test = [Path(p).name for p in
            (root / cfg["paths"]["processed"] / "splits" / "test.txt").read_text().split()]
    frames = [f for f in test if gt.get(f)]
    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))

    rows, objs = [], []
    bs = ec["predict_batch"]
    for start in range(0, len(frames), bs):
        batch = frames[start:start + bs]
        images = [cv2.imread(str(root / cfg["paths"]["processed"] / "images" / f)) for f in batch]
        preds = model.predict(images, imgsz=cfg["train"]["imgsz"], conf=ec["predict_conf"],
                              device=cfg["train"]["device"], verbose=False)
        for f, img, p in zip(batch, images, preds, strict=True):
            o = gt[f]
            boxes = np.array([x[2] for x in o], dtype=np.float64)
            cls_ids = [classes.index(x[1]) for x in o]
            xyxy = p.boxes.xyxy.cpu().numpy()
            dets = [Detection(*xyxy[k], int(p.boxes.cls[k]), float(p.boxes.conf[k]))
                    for k in range(len(xyxy))]
            hit = match_objects(boxes, cls_ids, dets, mc["conf"], mc["iou"])
            c = rms_contrast(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), boxes)
            video = parse_frame_name(f)[0]
            rows.append({"frame": f, "video": video, "contrast": c, "objects": len(o),
                         "hits": sum(h is not None for h in hit)})
            for (oid, label, _), h in zip(o, hit, strict=True):
                objs.append({"frame": f, "video": video, "cls": label, "object_id": oid,
                             "hit": h is not None, "contrast": c})
    edges = tertile_edges([r["contrast"] for r in rows])
    third_of = {r["frame"]: tertile(r["contrast"], edges) for r in rows}
    for r in rows:
        r["third"] = THIRDS[third_of[r["frame"]]]
    with open(res / "contrast_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({**r, "contrast": f"{r['contrast']:.5f}"} for r in rows)

    # reported classes = those meeting the reporting rule in the main breaking-point run
    clean = read_csv(res / "clean_objects.csv")
    elig = class_eligibility([(o["cls"], o["video"], int(o["object_id"])) for o in clean
                              if int(o["clean_found"])], classes, rc["min_found_objects"],
                             rc["min_videos"])
    reported = [c for c in classes if elig[c].eligible]
    comp = collections.Counter(o["cls"] for o in objs).most_common(2)
    pooled = (f"all classes pooled (largest: {comp[0][0]} {comp[0][1]}, "
              f"{comp[1][0]} {comp[1][1]} of {len(objs)} boxes)")
    groups = [(c, [o for o in objs if o["cls"] == c]) for c in reported] + [(pooled, objs)]

    md = ["# Rough real-water check: recall by background contrast (untouched test frames)", "",
          "**This is not validation.** Contrast thirds are made of largely different videos, "
          "and other things differ between videos (animals, camera position, light, time of "
          "day). It only shows whether real low-contrast frames go in the same direction as "
          "the simulator.", "",
          f"- Frames with labelled objects: {len(rows)} from {len({r['video'] for r in rows})} "
          f"videos; {len(objs)} labelled boxes.",
          "- Background RMS contrast = standard deviation of grey levels (0-1) outside all "
          f"labelled boxes. Thirds: low <= {edges[0]:.4f} < middle <= {edges[1]:.4f} < high.",
          f"- Recall = share of labelled boxes hit (right class, confidence >= {mc['conf']}, "
          f"IoU >= {mc['iou']}).", "", "## Frames and videos per third", "",
          "| third | frames | videos | videos with most of their frames in this third |",
          "|---|---:|---:|---|"]
    vid_major = {}
    for v in {r["video"] for r in rows}:
        c = collections.Counter(r["third"] for r in rows if r["video"] == v)
        t, n = c.most_common(1)[0]
        vid_major[v] = (t, n / sum(c.values()))
    for t in THIRDS:
        fr = [r for r in rows if r["third"] == t]
        maj = [v for v, (tt, _) in vid_major.items() if tt == t]
        md.append(f"| {t} | {len(fr)} | {len({r['video'] for r in fr})} | {len(maj)} |")
    purity = np.mean([s for _, s in vid_major.values()])
    md += ["", f"On average {purity:.0%} of a video's frames fall in a single third, so thirds "
           "mostly separate videos, not water conditions within a video.", "",
           "## Recall by third", "",
           "| group | third | boxes | animals | videos | recall |", "|---|---|---:|---:|---:|---:|"]
    plot.style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    x = np.arange(3)
    for name, g in groups:
        rec = []
        for i, t in enumerate(THIRDS):
            gg = [o for o in g if THIRDS[third_of[o["frame"]]] == t]
            r_ = np.mean([o["hit"] for o in gg]) if gg else np.nan
            rec.append(r_)
            md.append(f"| {name} | {t} | {len(gg)} | "
                      f"{len({(o['video'], o['object_id']) for o in gg})} | "
                      f"{len({o['video'] for o in gg})} | "
                      + ("-" if np.isnan(r_) else f"{r_:.2f}") + " |")
            if name != pooled and gg:
                ax.annotate(f"{len({o['video'] for o in gg})}v", (i, r_), textcoords="offset "
                            "points", xytext=(6, -3), fontsize=7, color=plot.TEXT_2)
        is_pooled = name == pooled
        ax.plot(x, rec, marker="o", ms=7, color=plot.OTHER if is_pooled else plot.colour(name),
                ls="--" if is_pooled else "-",
                label=("all classes pooled" if is_pooled else name))
    tick = [f"{t}\n({sum(1 for r in rows if r['third'] == t)} frames, "
            f"{len({r['video'] for r in rows if r['third'] == t})} videos)" for t in THIRDS]
    ax.set_xticks(x, tick)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("recall (share of labelled boxes detected)")
    ax.set_xlabel("background RMS contrast of the untouched frame (thirds)")
    fig.legend(fontsize=8, loc="outside lower center", ncol=4)
    ax.set_title("Rough real-water check - NOT validation: thirds mostly separate videos\n"
                 "(labels 'Nv' = number of videos behind each point)", loc="left", fontsize=9)
    plot.save(fig, res / cfg["analysis"]["figures_dir"] / "contrast_check.png",
              cfg["analysis"]["dpi"])
    (res / "contrast_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
