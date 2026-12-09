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
  python scripts/12_breaking_points.py --setting conf015
      # sensitivity run (config `sensitivity.settings`) on the main run's frames
      #   -> results/sensitivity/<setting>/, state in outputs/sensitivity/<setting>/
  python scripts/12_breaking_points.py --frames-from outputs/full_run/done_frames.txt \
      --out outputs/verify/main
      # reproducibility rerun of a stored frame list into a fresh folder (no eye-check pairs)
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import murk
from murk.analyze import class_eligibility, eligibility_table, loss_s, median_loss_s
from murk.data import parse_frame_name
from murk.degrade import k_bgr_from_rgb
from murk.experiment import evenly_spaced, sample_frames
from murk.pipeline import (
    BP_FIELDS,
    OBJ_FIELDS,
    FrameSearch,
    draw_pair,
    fmt,
    load_gt,
    read_csv,
    write_csv,
)
from murk.search import BREAK, DetectionCache, search_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", action="store_true", help="about 50 frames, to outputs/pilot")
    ap.add_argument("--setting", help="sensitivity setting name from config sensitivity.settings")
    ap.add_argument("--frames-from", help="file listing the frames to run (rerun check)")
    ap.add_argument("--out", help="output folder for a rerun check (with --frames-from)")
    args = ap.parse_args()
    if args.pilot and args.setting:
        ap.error("--pilot and --setting cannot be combined")
    if bool(args.frames_from) != bool(args.out) or (args.out and (args.pilot or args.setting)):
        ap.error("--frames-from and --out go together, without --pilot or --setting")

    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    dc, ec, sc, rc = cfg["data"], cfg["experiment"], cfg["search"], cfg["report"]
    classes = dc["class_names"]
    setting = cfg["sensitivity"]["settings"][args.setting] if args.setting else {}
    if args.out:
        out_dir = state_dir = root / args.out
    elif args.pilot:
        out_dir = state_dir = root / cfg["paths"]["outputs"] / "pilot"
    elif args.setting:
        out_dir = root / cfg["paths"]["results"] / "sensitivity" / args.setting
        state_dir = root / cfg["paths"]["outputs"] / "sensitivity" / args.setting
    else:
        out_dir = root / cfg["paths"]["results"]
        state_dir = root / cfg["paths"]["outputs"] / "full_run"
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
    if args.frames_from:
        frames = (root / args.frames_from).read_text().split()
    if args.setting:  # must be exactly the main run's frames
        main_done = root / cfg["paths"]["outputs"] / "full_run" / "done_frames.txt"
        if set(main_done.read_text().split()) != set(frames):
            raise SystemExit("sensitivity frames differ from the main run's frames; not running")

    # resume: keep only rows of frames recorded as done
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    for path, fields in ((bp_path, BP_FIELDS), (obj_path, OBJ_FIELDS)):
        write_csv(path, fields, [r for r in read_csv(path) if r["frame"] in done])
    todo = [f for f in frames if f not in done]
    print(f"test frames {len(test)}; sampled every {ec['frame_step']}th: {len(sampled)} "
          f"({len(with_objects)} with labelled objects); this run: {len(frames)} frames, "
          f"{len(frames) - len(todo)} already done, {len(todo)} to do")

    model = YOLO(str(root / cfg["paths"]["weights"] / "best.pt"))
    k_bgr = k_bgr_from_rgb(setting.get("k_rgb", cfg["degrade"]["k_rgb"]))
    conf = setting.get("conf", cfg["match"]["conf"])
    if conf < ec["predict_conf"]:
        raise SystemExit(f"hit-rule conf {conf} is below predict_conf {ec['predict_conf']}")
    print(f"hit-rule conf {conf}; k_bgr {k_bgr.tolist()}")
    blur_levels = [float(b) for b in sc["blur_levels"]]
    # eye-check images are dataset frames: kept under outputs/ (git-ignored), never in results/
    check_dir = out_dir / "check" if args.pilot else state_dir / "check_pairs"
    draw_checks = not (args.setting or args.out)
    if draw_checks:
        check_dir.mkdir(exist_ok=True)
    # eye-check pairs: at most check_per_cell per (class, sigma), one video per cell;
    # existing files are counted so a resumed run continues the selection
    cells: dict[tuple[str, float], set[str]] = collections.defaultdict(set)
    for f in check_dir.glob("*__*__sigma*__obj*.jpg"):
        fr, cls_name, sg, _ = f.stem.split("__")
        cells[(cls_name, float(sg[len("sigma"):]))].add(parse_frame_name(fr + ".png")[0])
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
                    cell = cells[(o["cls"], sigma)]
                    if (draw_checks and r.outcome == BREAK and video not in cell
                            and len(cell) < ec["check_per_cell"]):
                        draw_pair(fs, r.object_id, sigma, r.s_found, r.s_break,
                                  check_dir / f"{frame[:-4]}__{o['cls']}__sigma{sigma:g}"
                                              f"__obj{o['object_id']}.jpg", cfg)
                        cell.add(video)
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
    s_max = cfg["degrade"]["s_max"]
    md = ["# Breaking-point run summary", "",
          "Medians count lost_at_zero as s = 0 and survives_max as above s_max "
          f"({s_max:g}); they are not taken over break outcomes only.", "",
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
           "non-monotonic | median loss s (all objects) |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for sg in sorted({float(r["sigma"]) for r in bp}):
        rows = [r for r in bp if float(r["sigma"]) == sg]
        oc = collections.Counter(r["outcome"] for r in rows)
        med = median_loss_s([loss_s(r["outcome"], r["s_break"] or None) for r in rows], s_max)
        md.append(f"| {sg:g} | {len(rows)} | {oc[BREAK]} | {oc['lost_at_zero']} | "
                  f"{oc['survives_max']} | {sum(int(r['non_monotonic']) for r in rows)} | {med} |")
    md += ["", "## Outcomes by class (all blur levels)", "",
           "| class | animals (tracks) | videos | rows | break | lost_at_zero | survives_max "
           "| median loss s, sigma 0 (all objects) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in classes:
        rows = [r for r in bp if r["cls"] == c]
        if not rows:
            continue
        oc = collections.Counter(r["outcome"] for r in rows)
        med = median_loss_s([loss_s(r["outcome"], r["s_break"] or None) for r in rows
                             if float(r["sigma"]) == 0], s_max)
        md.append(f"| {c} | {counts[c].tracks} | {counts[c].videos} | {len(rows)} | "
                  f"{oc[BREAK]} | {oc['lost_at_zero']} | "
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
