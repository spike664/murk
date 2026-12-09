"""Phase 6: gallery of last-detected vs first-missed images (main run, reported classes).

Cases, chosen by rule from results/breaking_points.csv:
- typical: per reported class, at blur sigma 0 and at the middle blur level, the 'break' object
  whose s_break is closest to that class's median loss s;
- unusual: the earliest loss at sigma 0 among reported classes, a non-monotonic (flickering)
  object, and the reported-class object that survives the most murk at the strongest blur.
Each case is redrawn with the detector, and the script checks that the object is still found
at s_found and lost at s_break (as stored).

The image contains dataset frames, so it carries the dataset credit and licence
(Brackish Dataset, Pedersen et al. 2019, CC BY-SA 4.0).
Writes results/figures/gallery.png. Usage: python scripts/16_gallery.py
"""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib import pyplot as plt
from ultralytics import YOLO

import murk
from murk import plot
from murk.analyze import class_eligibility, loss_s, median_or_inf
from murk.degrade import k_bgr_from_rgb
from murk.pipeline import FrameSearch, load_gt, read_csv

GT, PRED = (0, 200, 0), (230, 40, 40)  # RGB: labelled box, detections


def pick_cases(bp: list[dict], reported: list[str], sigmas: list[float]) -> list[tuple]:
    """(kind, row) pairs by the rules in the module docstring."""
    cases = []
    mid = sigmas[len(sigmas) // 2]
    for c in reported:
        for sg in (sigmas[0], mid):
            rows = [r for r in bp if r["cls"] == c and float(r["sigma"]) == sg]
            med = median_or_inf([loss_s(r["outcome"], r["s_break"] or None) for r in rows])
            br = [r for r in rows if r["outcome"] == "break"]
            if br and np.isfinite(med):
                cases.append(("typical", min(br, key=lambda r: abs(float(r["s_break"]) - med))))
    rep = [r for r in bp if r["cls"] in reported and r["outcome"] == "break"]

    def fresh(rows):  # prefer animals not shown yet, so the unusual cases vary
        used = {(r["video"], r["object_id"]) for _, r in cases}
        return [r for r in rows if (r["video"], r["object_id"]) not in used] or rows

    s0 = fresh([r for r in rep if float(r["sigma"]) == sigmas[0]])
    cases.append(("unusual: earliest loss, no blur", min(s0, key=lambda r: float(r["s_break"]))))
    nm = fresh([r for r in rep if int(r["non_monotonic"])])
    if nm:
        cases.append(("unusual: flickers (non-monotonic)",
                      max(nm, key=lambda r: float(r["s_break"]))))
    top = fresh([r for r in rep if float(r["sigma"]) == sigmas[-1]])
    cases.append(("unusual: most murk survived, strongest blur",
                  max(top, key=lambda r: float(r["s_break"]))))
    return cases


def crop_pair(model, cfg, gt, row, k_bgr):
    frame = row["frame"]
    objs = gt[frame]
    classes = cfg["data"]["class_names"]
    boxes = np.array([o[2] for o in objs], dtype=np.float64)
    image = cv2.imread(str(murk.PROJECT_ROOT / cfg["paths"]["processed"] / "images" / frame))
    fs = FrameSearch(model, image, boxes, [classes.index(o[1]) for o in objs], cfg,
                     cfg["match"]["conf"], k_bgr)
    idx = next(i for i, o in enumerate(objs)
               if str(o[0]) == row["object_id"] and f"{o[2][0]:.4f}" == row["x1"])
    sigma = float(row["sigma"])
    x1, y1, x2, y2 = boxes[idx]
    m = cfg["analysis"]["crop_margin"]
    H, W = image.shape[:2]
    c1, r1 = max(int(x1) - m, 0), max(int(y1) - m, 0)
    c2, r2 = min(int(x2) + m, W), min(int(y2) + m, H)
    out, ok = [], []
    scale = max(1.0, (r2 - r1) / 220)  # crops are resized to ~220 px high: keep labels legible
    for s, want in ((float(row["s_found"]), True), (float(row["s_break"]), False)):
        found = fs.found(None, s, sigma)
        ok.append((idx in found) == want)
        img = cv2.cvtColor(fs.degraded(s, sigma), cv2.COLOR_BGR2RGB).copy()
        for d in fs.memo[(s, sigma)][1]:
            if d.conf >= fs.conf:
                cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), PRED,
                              round(2 * scale))
                cv2.putText(img, f"{classes[d.cls]} {d.conf:.2f}",
                            (int(d.x1) + 3, int(d.y1) + round(14 * scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, PRED, round(scale),
                            cv2.LINE_AA)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GT, round(scale))
        out.append(img[r1:r2, c1:c2])
    return out, all(ok)


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    res = root / cfg["paths"]["results"]
    rc = cfg["report"]
    sigmas = [float(s) for s in cfg["search"]["blur_levels"]]
    clean = read_csv(res / "clean_objects.csv")
    elig = class_eligibility([(o["cls"], o["video"], int(o["object_id"])) for o in clean
                              if int(o["clean_found"])], cfg["data"]["class_names"],
                             rc["min_found_objects"], rc["min_videos"])
    reported = [c for c, e in elig.items() if e.eligible]
    bp = read_csv(res / "breaking_points.csv")
    cases = pick_cases(bp, reported, sigmas)
    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    k_bgr = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    gt = load_gt(cfg)

    plot.style()
    ncol, tile_h, gap = 3, 220, 8
    nrow = -(-len(cases) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow + 0.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.75 / (3.0 * nrow + 0.6), bottom=0.06,
                        wspace=0.04, hspace=0.42)
    checks = []
    for ax in axes.ravel():
        ax.axis("off")
    for i, (kind, row) in enumerate(cases):
        (a, b), ok = crop_pair(model, cfg, gt, row, k_bgr)
        checks.append(ok)
        a, b = (cv2.resize(x, (round(x.shape[1] * tile_h / x.shape[0]), tile_h)) for x in (a, b))
        tile = np.hstack([a, np.full((tile_h, gap, 3), 255, np.uint8), b])
        ax = axes.ravel()[i]
        ax.imshow(tile)
        ax.set_title(f"{row['cls']}, blur sigma {float(row['sigma']):g} px - {kind}\n"
                     f"left: last found, s = {float(row['s_found']):.2f}   "
                     f"right: first missed, s = {float(row['s_break']):.2f}",
                     fontsize=8.5, loc="left")
    fig.suptitle("Last detected vs first missed (murk s in simulator units; green = labelled "
                 "box, red = detections (class, confidence) >= "
                 f"{cfg['match']['conf']})", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.015, plot.CREDIT, fontsize=8, color=plot.TEXT_2, ha="left", va="bottom")
    out = plot.save(fig, res / cfg["analysis"]["figures_dir"] / "gallery.png",
                    cfg["analysis"]["dpi"])
    print(f"wrote {out}; {len(cases)} cases; found at s_found and lost at s_break as stored: "
          f"{sum(checks)} of {len(checks)}")
    for (kind, row), ok in zip(cases, checks, strict=True):
        print(f"- {kind}: {row['cls']} {row['frame']} obj {row['object_id']} sigma {row['sigma']}"
              f" s {row['s_found']} -> {row['s_break']} {'OK' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
