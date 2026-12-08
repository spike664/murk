"""Phase 5.2: check the coarse-scan + bisection search against an exhaustive grid.

Runs on the pilot frames (outputs/pilot/done_frames.txt). For every object found in the clean
frame and every blur level, both searches are run in the same process on the same memoised
detector results, so differences come from the search method alone. The rerun bisection is
also compared with the stored pilot CSV as a reproducibility check.

Writes results/grid_vs_bisection.md and outputs/grid_check/pairs.csv.
Usage: python scripts/13_grid_check.py
"""

from __future__ import annotations

import collections
import csv
import time

import cv2
import numpy as np
from ultralytics import YOLO

import murk
from murk.analyze import compare_search
from murk.data import parse_frame_name
from murk.degrade import k_bgr_from_rgb
from murk.pipeline import FrameSearch, fmt, load_gt, read_csv
from murk.search import DetectionCache, grid_breaking_points, s_values, search_frame


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    sc, dc, ag = cfg["search"], cfg["data"], cfg["search"]["agreement"]
    s_max = cfg["degrade"]["s_max"]
    classes = dc["class_names"]
    pilot_dir = root / cfg["paths"]["outputs"] / "pilot"
    frames = (pilot_dir / "done_frames.txt").read_text().split()
    stored = {(r["frame"], int(r["object_id"]), r["x1"], float(r["sigma"])):
              (r["outcome"], r["s_break"]) for r in read_csv(pilot_dir / "breaking_points.csv")}
    gt = load_gt(cfg)
    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    k_bgr = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    blur_levels = [float(b) for b in sc["blur_levels"]]
    grid_s = s_values(s_max, sc["grid_s_step"]).tolist()

    bis, grd, meta = {}, {}, {}
    calls_bis = calls_grid = calls_union = 0
    t0 = time.perf_counter()
    for n, frame in enumerate(frames, 1):
        objs = gt[frame]
        boxes = np.array([o[2] for o in objs], dtype=np.float64)
        image = cv2.imread(str(root / cfg["paths"]["processed"] / "images" / frame))
        fs = FrameSearch(model, image, boxes, [classes.index(o[1]) for o in objs], cfg,
                         cfg["match"]["conf"],
                         k_bgr, batch_values=grid_s)
        cb, cg = DetectionCache(fs.found), DetectionCache(fs.found)
        searched = sorted(cb(frame, 0.0, 0.0))
        cg(frame, 0.0, 0.0)
        for sigma in blur_levels:
            for r in search_frame(cb, frame, searched, sigma, s_max, sc["coarse_step"],
                                  sc["tolerance"]):
                key = (frame, objs[r.object_id][0], fmt(objs[r.object_id][2][0]), sigma)
                bis[key] = (r.outcome, r.s_break)
                meta[key] = {"cls": objs[r.object_id][1], "video": parse_frame_name(frame)[0],
                             "nm_bis": r.non_monotonic}
        for r in grid_breaking_points(cg, {frame: searched}, blur_levels, s_max, sc["grid_s_step"]):
            key = (frame, objs[r.object_id][0], fmt(objs[r.object_id][2][0]), r.sigma)
            grd[key] = (r.outcome, r.s_break)
            meta[key]["nm_grid"] = r.non_monotonic
        calls_bis, calls_grid = calls_bis + cb.calls, calls_grid + cg.calls
        calls_union += len(fs.memo)
        print(f"[{n}/{len(frames)}] {frame}: {len(searched)} objects, bisection {cb.calls} calls,"
              f" grid {cg.calls} calls", flush=True)
    elapsed = time.perf_counter() - t0

    a = compare_search(bis, grd, ag["max_s_diff"])
    nm_keys = [k for k in bis if meta[k]["nm_bis"] or meta[k]["nm_grid"]]
    clean_keys = [k for k in bis if k not in set(nm_keys)]
    a_nm = compare_search(bis, grd, ag["max_s_diff"], nm_keys)
    a_mono = compare_search(bis, grd, ag["max_s_diff"], clean_keys)
    same_as_stored = sum(stored.get(k) == (v[0], fmt(v[1])) for k, v in bis.items())
    ok = a.outcome_share >= ag["min_outcome_agreement"] and a.within_share >= ag["min_within_share"]

    def block(title, x):
        d = np.abs(np.array(x.diffs)) if x.diffs else np.array([np.nan])
        return [f"### {title}", "",
                f"- (object, blur) pairs: {x.pairs}",
                f"- same outcome: {x.outcome_agree} ({x.outcome_share:.1%})",
                f"- both break: {x.both_break}; |difference| <= {ag['max_s_diff']}: {x.within} "
                f"({x.within_share:.1%})",
                f"- |s_break(bisection) - s_break(grid)|: median {np.nanmedian(d):.3f}, "
                f"95th percentile {np.nanpercentile(d, 95):.3f}, max {np.nanmax(d):.3f}",
                "- outcome pairs (bisection -> grid): "
                + ", ".join(f"{b} -> {g}: {c}" for (b, g), c in sorted(x.confusion.items())), ""]

    md = ["# Phase 5.2: bisection vs exhaustive grid (pilot frames)", "",
          f"- Frames: {len(frames)}; blur levels {blur_levels}; grid step {sc['grid_s_step']} "
          f"({len(grid_s)} s values); bisection: coarse step {sc['coarse_step']}, "
          f"tolerance {sc['tolerance']}",
          f"- Criterion fixed before running (config `search.agreement`): outcome agreement >= "
          f"{ag['min_outcome_agreement']:.0%} and >= {ag['min_within_share']:.0%} of both-break "
          f"pairs within {ag['max_s_diff']} in s.",
          f"- **Result: {'AGREES well enough' if ok else 'DOES NOT agree well enough'}**", "",
          "## Detector calls (distinct degraded images, incl. the clean frame)", "",
          f"- Bisection: {calls_bis}; grid: {calls_grid}; bisection uses "
          f"{calls_bis / calls_grid:.1%} of the grid's calls "
          f"({1 - calls_bis / calls_grid:.1%} saved)",
          f"- Wall time for both together: {elapsed:.0f} s ({calls_union} distinct images)", "",
          "## Agreement", ""]
    md += block("All pairs", a)
    md += block(f"Non-monotonic pairs (flagged by bisection {sum(meta[k]['nm_bis'] for k in bis)}, "
                f"by grid {sum(meta[k]['nm_grid'] for k in bis)}; either: {len(nm_keys)})", a_nm)
    md += block("Monotonic pairs (neither flags non-monotonic)", a_mono)
    by_cls = collections.Counter(meta[k]["cls"] for k in bis if bis[k][0] != grd[k][0])
    md += ["## Other", "",
           f"- Outcome disagreements by class: {dict(by_cls) or 'none'}",
           f"- Reproducibility: rerun bisection equals the stored pilot CSV for "
           f"{same_as_stored} of "
           f"{len(bis)} pairs (stored pilot: {len(stored)} pairs)."]
    out = root / cfg["paths"]["results"] / "grid_vs_bisection.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    pairs_dir = root / cfg["paths"]["outputs"] / "grid_check"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    with open(pairs_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "object_id", "x1", "sigma", "cls", "bis_outcome", "bis_s_break",
                    "grid_outcome", "grid_s_break", "nm_bisection", "nm_grid"])
        for k in bis:
            w.writerow([*k, meta[k]["cls"], bis[k][0], fmt(bis[k][1]), grd[k][0], fmt(grd[k][1]),
                        int(meta[k]["nm_bis"]), int(meta[k]["nm_grid"])])
    print("\n".join(md))


if __name__ == "__main__":
    main()
