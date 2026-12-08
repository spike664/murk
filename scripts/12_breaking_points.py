"""Phase 5: per-object breaking points on the test split.

For every sampled test frame:
  1. detect on the undegraded frame; only objects found there (hit rule) enter the search,
     the others are counted as excluded;
  2. for each blur level, find the lowest murk strength s that loses each object
     (coarse scan + bisection, src/murk/search.py). One detector call on a degraded frame
     serves every object in it.

Outputs (one directory per run):
  breaking_points.csv  one row per searched object per blur level
  clean_objects.csv    one row per labelled object in the sampled frames (found clean or not)
  done_frames.txt      frames finished; a rerun skips them (resume)
  summary.md           counts, outcomes, detector calls, timing, reporting-rule table

Usage:
  python scripts/12_breaking_points.py --pilot      # ~50 frames -> outputs/pilot/
  python scripts/12_breaking_points.py              # full run   -> results/
"""

from __future__ import annotations

import argparse
import collections
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import murk
from murk.analyze import class_eligibility, eligibility_table
from murk.data import clip_box, parse_frame_name, read_aau_csv
from murk.degrade import degrade, k_bgr_from_rgb, water_color
from murk.detect import Detection, match_objects
from murk.experiment import applied_sigma, evenly_spaced, sample_frames
from murk.search import BREAK, DetectionCache, s_values, search_frame

BP_FIELDS = ["video", "frame", "object_id", "cls", "x1", "y1", "x2", "y2", "area_px",
             "clean_conf", "sigma", "sigma_applied_px", "outcome", "s_break", "s_found",
             "non_monotonic"]
OBJ_FIELDS = ["video", "frame", "object_id", "cls", "x1", "y1", "x2", "y2", "area_px",
              "clean_found", "clean_conf"]
GT_COLOUR, PRED_COLOUR = (0, 255, 0), (0, 0, 255)


class FrameSearch:
    """Detector calls for one frame: degrade, predict in batches, match to labels."""

    def __init__(self, model, image, gt_boxes, gt_cls, cfg, conf, k_bgr):
        ec, dc = cfg["experiment"], cfg["data"]
        self.model, self.image, self.cfg, self.conf, self.k_bgr = model, image, cfg, conf, k_bgr
        self.gt_boxes, self.gt_cls = gt_boxes, gt_cls
        self.water = water_color(image, gt_boxes)
        self.coarse = set(s_values(cfg["degrade"]["s_max"], cfg["search"]["coarse_step"]).tolist())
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", action="store_true", help="about 50 frames, to outputs/pilot")
    args = ap.parse_args()

    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    dc, ec, sc, rc = cfg["data"], cfg["experiment"], cfg["search"], cfg["report"]
    classes = dc["class_names"]
    out_dir = root / (cfg["paths"]["outputs"] + "/pilot" if args.pilot else cfg["paths"]["results"])
    state_dir = out_dir if args.pilot else root / cfg["paths"]["outputs"] / "full_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    bp_path, obj_path = out_dir / "breaking_points.csv", out_dir / "clean_objects.csv"
    done_path = state_dir / "done_frames.txt"

    gt = load_gt(cfg)
    test = [parse_frame_name(Path(p).name) for p in
            (root / cfg["paths"]["processed"] / "splits" / "test.txt").read_text().split()]
    sampled = sample_frames(test, ec["frame_step"])
    names = [f"{v}-{i:0{dc['frame_index_digits']}d}{dc['image_ext']}" for v, i in sampled]
    with_objects = [n for n in names if gt.get(n)]
    frames = evenly_spaced(with_objects, ec["pilot_frames"]) if args.pilot else with_objects

    # resume: keep only rows of frames recorded as done
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    for path, fields in ((bp_path, BP_FIELDS), (obj_path, OBJ_FIELDS)):
        write_csv(path, fields, [r for r in read_csv(path) if r["frame"] in done])
    todo = [f for f in frames if f not in done]
    print(f"test frames {len(test)}; sampled every {ec['frame_step']}th: {len(sampled)} "
          f"({len(with_objects)} with labelled objects); this run: {len(frames)} frames, "
          f"{len(frames) - len(todo)} already done, {len(todo)} to do")

    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    k_bgr = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    conf = cfg["match"]["conf"]
    blur_levels = [float(b) for b in sc["blur_levels"]]
    check_left = ec["check_pairs"] if args.pilot else 0
    check_dir = out_dir / "check"
    timings = []
    for n_done, frame in enumerate(todo, 1):
        t0 = time.perf_counter()
        video, _ = parse_frame_name(frame)
        image = cv2.imread(str(root / cfg["paths"]["processed"] / "images" / frame))
        objs = gt[frame]
        boxes = np.array([o[2] for o in objs], dtype=np.float64)
        cls_ids = [classes.index(o[1]) for o in objs]
        fs = FrameSearch(model, image, boxes, cls_ids, cfg, conf, k_bgr)
        cache = DetectionCache(fs.found)
        clean = cache(frame, 0.0, 0.0)
        obj_rows = []
        for i, (oid, label, (x1, y1, x2, y2)) in enumerate(objs):
            obj_rows.append({"video": video, "frame": frame, "object_id": oid, "cls": label,
                             "x1": fmt(x1), "y1": fmt(y1), "x2": fmt(x2), "y2": fmt(y2),
                             "area_px": fmt(float((x2 - x1) * (y2 - y1))),
                             "clean_found": int(i in clean), "clean_conf": fmt(fs.clean_conf(i))})
        searched = sorted(clean)
        bp_rows = []
        if searched:
            for sigma in blur_levels:
                for r in search_frame(cache, frame, searched, sigma, cfg["degrade"]["s_max"],
                                      sc["coarse_step"], sc["tolerance"]):
                    o = obj_rows[r.object_id]
                    bp_rows.append({**{k: o[k] for k in OBJ_FIELDS[:9]},
                                    "clean_conf": o["clean_conf"], "sigma": fmt(sigma),
                                    "sigma_applied_px": fmt(fs.scale(sigma)),
                                    "outcome": r.outcome, "s_break": fmt(r.s_break),
                                    "s_found": fmt(r.s_found),
                                    "non_monotonic": int(r.non_monotonic)})
                    if check_left and r.outcome == BREAK and sigma in (blur_levels[0],
                                                                       blur_levels[-1]):
                        check_dir.mkdir(exist_ok=True)
                        draw_pair(fs, r.object_id, sigma, r.s_found, r.s_break,
                                  check_dir / f"{frame[:-4]}_obj{o['object_id']}_{o['cls']}"
                                              f"_sigma{sigma:g}.jpg", cfg)
                        check_left -= 1
        write_csv(bp_path, BP_FIELDS, bp_rows, mode="a")
        write_csv(obj_path, OBJ_FIELDS, obj_rows, mode="a")
        with open(done_path, "a", encoding="utf-8") as f:
            f.write(frame + "\n")
        dt = time.perf_counter() - t0
        timings.append((frame, len(objs), len(searched), cache.calls, fs.images_predicted, dt))
        print(f"[{n_done}/{len(todo)}] {frame}: {len(objs)} labelled, {len(searched)} searched, "
              f"{cache.calls} detector calls, {dt:.1f} s", flush=True)

    write_summary(out_dir, read_csv(bp_path), read_csv(obj_path), timings, frames, cfg, rc,
                  classes, len(sampled), len(with_objects))


def write_summary(out_dir, bp, objs, timings, frames, cfg, rc, classes, n_sampled, n_with):
    md = ["# Breaking-point run summary", "",
          f"- Frames in this run: {len(frames)} (of {n_with} sampled test frames with labelled "
          f"objects; {n_sampled} sampled in total, every {cfg['experiment']['frame_step']}th "
          "frame per video)",
          f"- Videos: {len({parse_frame_name(f)[0] for f in frames})}",
          f"- Labelled objects: {len(objs)}; found clean: "
          f"{sum(int(o['clean_found']) for o in objs)}", "",
          "## Clean detection and exclusions by class", "",
          "| class | labelled | found clean (searched) | excluded | distinct tracks found "
          "| videos found |",
          "|---|---:|---:|---:|---:|---:|"]
    found_rows = [(o["cls"], o["video"], int(o["object_id"])) for o in objs
                  if int(o["clean_found"])]
    counts = class_eligibility(found_rows, classes, rc["min_found_objects"], rc["min_videos"])
    for c in classes:
        lab = sum(o["cls"] == c for o in objs)
        md.append(f"| {c} | {lab} | {counts[c].boxes} | {lab - counts[c].boxes} | "
                  f"{counts[c].tracks} | {counts[c].videos} |")
    md += ["", "## Reporting rule", "",
           eligibility_table(counts, rc["min_found_objects"], rc["min_videos"]), "",
           "## Outcomes by blur level (all classes)", "",
           "| sigma (px, original size) | objects | break | lost_at_zero | survives_max | "
           "non-monotonic | median s_break |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for sg in sorted({float(r["sigma"]) for r in bp}):
        rows = [r for r in bp if float(r["sigma"]) == sg]
        oc = collections.Counter(r["outcome"] for r in rows)
        sb = [float(r["s_break"]) for r in rows if r["outcome"] == BREAK]
        md.append(f"| {sg:g} | {len(rows)} | {oc[BREAK]} | {oc['lost_at_zero']} | "
                  f"{oc['survives_max']} | {sum(int(r['non_monotonic']) for r in rows)} | "
                  f"{np.median(sb):.2f} |" if sb else
                  f"| {sg:g} | {len(rows)} | 0 | {oc['lost_at_zero']} | {oc['survives_max']} | "
                  f"{sum(int(r['non_monotonic']) for r in rows)} | - |")
    md += ["", "## Outcomes by class (all blur levels)", "",
           "| class | rows | break | lost_at_zero | survives_max | median s_break (sigma 0) |",
           "|---|---:|---:|---:|---:|---:|"]
    for c in classes:
        rows = [r for r in bp if r["cls"] == c]
        if not rows:
            continue
        oc = collections.Counter(r["outcome"] for r in rows)
        sb0 = [float(r["s_break"]) for r in rows
               if r["outcome"] == BREAK and float(r["sigma"]) == 0]
        med = f"{np.median(sb0):.2f}" if sb0 else "-"
        md.append(f"| {c} | {len(rows)} | {oc[BREAK]} | {oc['lost_at_zero']} | "
                  f"{oc['survives_max']} | {med} |")
    if timings:
        t = np.array([x[5] for x in timings])
        calls = np.array([x[3] for x in timings])
        searched = np.array([x[2] for x in timings])
        md += ["", "## Cost (frames run in this invocation)", "",
               f"- Detector calls (distinct degraded images): {calls.sum()} "
               f"({calls.mean():.1f} per frame; {calls.sum() / max(searched.sum(), 1):.1f} "
               "per searched object)",
               f"- Time: {t.sum():.0f} s total, {t.mean():.2f} s per frame "
               f"(median {np.median(t):.2f}, max {t.max():.2f})",
               f"- Time per detector call: {t.sum() / calls.sum() * 1000:.0f} ms "
               "(degradation + prediction + matching)"]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
