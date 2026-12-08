"""Phase 4 follow-up: why are some classes weak? Uses the VAL split only (never test).

Checks, in order:
  1. class names agree between config, dataset yaml and the trained model
  2. every YOLO label file matches the AAU CSV (all frames, all boxes)
  3. per split and class: instances, frames, videos, box sizes
  4. Ultralytics val metrics per class
  5. own matching at the Phase 5 hit rule: recall per class, per video, by size, and
     class-agnostic recall (found but given another class)
  6. draws val images with labels (green) and predictions (red) for the inspected classes

Usage: python scripts/10_diagnose_val.py
Writes outputs/val_diagnosis/report.md and images.
"""

from __future__ import annotations

import collections
import csv
import random

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

import murk
from murk.data import SPLITS, clip_box, parse_frame_name, read_aau_csv, yolo_to_xyxy
from murk.detect import Detection, match_objects

GT_COLOUR, PRED_COLOUR = (0, 255, 0), (0, 0, 255)


def load_labels(path, W, H):
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    cls = [int(r[0]) for r in rows]
    boxes = np.array([yolo_to_xyxy(*map(float, r[1:]), W, H) for r in rows]).reshape(-1, 4)
    return cls, boxes


def collect(model: YOLO, frame_rows: list[dict], cfg: dict) -> tuple[list[tuple], dict]:
    """Predict on frames and match to labels at the hit rule.

    Returns (per-object rows (frame, video, class, area, hit, hit_agnostic, class given),
    predictions per image path).
    """
    dc, mc, gc = cfg["data"], cfg["match"], cfg["diagnose"]
    proc = murk.PROJECT_ROOT / cfg["paths"]["processed"]
    W, H, classes = dc["frame_width"], dc["frame_height"], dc["class_names"]
    preds: dict[str, list[Detection]] = {}
    paths = [str(proc / "images" / r["frame"]) for r in frame_rows]
    for start in range(0, len(paths), gc["predict_batch"]):
        batch = paths[start:start + gc["predict_batch"]]
        results = model.predict(batch, imgsz=cfg["train"]["imgsz"], conf=mc["conf"],
                                device=cfg["train"]["device"], verbose=False)
        for path, res in zip(batch, results, strict=True):
            xyxy = res.boxes.xyxy.cpu().numpy()
            preds[path] = [Detection(*xyxy[k], int(res.boxes.cls[k]), float(res.boxes.conf[k]))
                           for k in range(len(xyxy))]
    per_obj = []
    for r in frame_rows:
        path = str(proc / "images" / r["frame"])
        cls, bx = load_labels((proc / "labels" / r["frame"]).with_suffix(".txt"), W, H)
        hit = match_objects(bx, cls, preds[path], mc["conf"], mc["iou"])
        hit_any = match_objects(bx, cls, preds[path], mc["conf"], mc["iou"], class_aware=False)
        for k, c in enumerate(cls):
            area = (bx[k, 2] - bx[k, 0]) * (bx[k, 3] - bx[k, 1])
            given = classes[preds[path][hit_any[k]].cls] if hit_any[k] is not None else None
            per_obj.append((r["frame"], r["video"], classes[c], area, hit[k] is not None,
                            hit_any[k] is not None, given))
    return per_obj, preds


def main() -> None:
    cfg = murk.load_config()
    dc, mc, gc = cfg["data"], cfg["match"], cfg["diagnose"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    proc = murk.PROJECT_ROOT / cfg["paths"]["processed"]
    W, H, classes = dc["frame_width"], dc["frame_height"], dc["class_names"]
    out = murk.PROJECT_ROOT / cfg["paths"]["outputs"] / "val_diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    md: list[str] = ["# Val diagnosis (val split only; test not used)", ""]
    say = md.append

    # 1. names
    model = YOLO(str(murk.PROJECT_ROOT / cfg["paths"]["weights"] / "best.pt"))
    yaml_names = yaml.safe_load((proc / "brackish.yaml").read_text())["names"]
    model_names = [model.names[i] for i in range(len(model.names))]
    yaml_list = [yaml_names[i] for i in range(len(yaml_names))]
    ok = model_names == yaml_list == classes
    say(f"## 1. Class names\n\nconfig = dataset yaml = model: **{ok}** ({model_names})\n")

    # 2. labels vs AAU
    boxes = []
    for name in dc["annotation_csvs"]:
        boxes += read_aau_csv(root / dc["annotations_dir"] / name)
    by_frame = collections.defaultdict(list)
    for b in boxes:
        by_frame[b.frame].append(b)
    with open(proc / "frames.csv", encoding="utf-8") as f:
        frames = list(csv.DictReader(f))
    mismatched, n_boxes, worst = [], 0, 0.0
    for r in frames:
        cls, bx = load_labels((proc / "labels" / r["frame"]).with_suffix(".txt"), W, H)
        exp = [(classes.index(b.label), clip_box(b.x1, b.y1, b.x2, b.y2, W, H))
               for b in by_frame.get(r["frame"], [])]
        exp = [(c, e) for c, e in exp if e is not None]
        if len(exp) != len(cls) or any(c != ec for c, (ec, _) in zip(cls, exp, strict=False)):
            mismatched.append(r["frame"])
            continue
        for b, (_, e) in zip(bx, exp, strict=True):
            worst = max(worst, float(np.abs(b - np.array(e)).max()))
        n_boxes += len(cls)
    say(f"## 2. Label files vs AAU CSV\n\nAll {len(frames)} frames, {n_boxes} boxes compared: "
        f"{len(mismatched)} frames with a count or class mismatch; max corner error "
        f"{worst:.4f} px.\n")

    # 3. per split stats
    split_of = {}
    for s in SPLITS:
        for v in (murk.PROJECT_ROOT / cfg["paths"]["results"] / "splits" / f"{s}_videos.txt"
                  ).read_text().split():
            split_of[v] = s
    scale = cfg["train"]["imgsz"] / W
    small_area = (gc["small_side_px"] / scale) ** 2
    stats = {(s, c): {"n": 0, "frames": set(), "videos": set(), "area": [], "w": [], "h": []}
             for s in SPLITS for c in classes}
    for b in boxes:
        v = parse_frame_name(b.frame)[0]
        st = stats[(split_of[v], b.label)]
        st["n"] += 1
        st["frames"].add(b.frame)
        st["videos"].add(v)
        st["w"].append(b.x2 - b.x1)
        st["h"].append(b.y2 - b.y1)
        st["area"].append((b.x2 - b.x1) * (b.y2 - b.y1))
    say("## 3. Instances, videos and box sizes (pixels at 960x540; model input is "
        f"{cfg['train']['imgsz']} px wide, x{scale:.3f})\n")
    say(f"'small' = area below ({gc['small_side_px']} px at model input)^2 = "
        f"{small_area:.0f} px^2 at 960x540.\n")
    say("| class | split | boxes | frames | videos | median w x h | area p10 / p50 / p90 | small |")
    say("|---|---|---:|---:|---:|---|---|---:|")
    for c in classes:
        for s in ("train", "val"):
            st = stats[(s, c)]
            a = np.array(st["area"])
            say(f"| {c} | {s} | {st['n']} | {len(st['frames'])} | {len(st['videos'])} | "
                f"{np.median(st['w']):.0f} x {np.median(st['h']):.0f} | "
                f"{np.percentile(a, 10):.0f} / {np.median(a):.0f} / {np.percentile(a, 90):.0f} | "
                f"{(a < small_area).mean():.0%} |")
    say("")
    say("Movement: centre shift of the same object ID between consecutive labelled frames "
        "(px at 960x540), all splits:\n")
    tracks = collections.defaultdict(dict)
    for b in boxes:
        v, i = parse_frame_name(b.frame)
        tracks[(v, b.object_id, b.label)][i] = ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)
    shift = collections.defaultdict(list)
    for (_, _, label), pts in tracks.items():
        idx = sorted(pts)
        for a, b2 in zip(idx, idx[1:], strict=False):
            if b2 - a == 1:
                shift[label].append(float(np.hypot(*np.subtract(pts[b2], pts[a]))))
    say("| class | pairs | median shift | share under 1 px |")
    say("|---|---:|---:|---:|")
    for c in classes:
        s = np.array(shift[c])
        say(f"| {c} | {len(s)} | {np.median(s):.1f} | {(s < 1).mean():.0%} |")
    say("")

    # 4. Ultralytics val
    metrics = model.val(data=str(proc / "brackish.yaml"), split="val", imgsz=cfg["train"]["imgsz"],
                        batch=cfg["train"]["batch"], workers=cfg["train"]["workers"],
                        device=cfg["train"]["device"], plots=False, verbose=False)
    say("## 4. Ultralytics val metrics (best.pt)\n")
    say("| class | P | R | mAP50 | mAP50-95 |")
    say("|---|---:|---:|---:|---:|")
    for i, c in enumerate(classes):
        p, r, ap50, ap = metrics.box.class_result(i)
        say(f"| {c} | {p:.3f} | {r:.3f} | {ap50:.3f} | {ap:.3f} |")
    say(f"| all | {metrics.box.mp:.3f} | {metrics.box.mr:.3f} | {metrics.box.map50:.3f} | "
        f"{metrics.box.map:.3f} |\n")

    # 5. own matching on val (and on a sample of train frames for comparison)
    val_frames = [r for r in frames if split_of[r["video"]] == "val"]
    per_obj, preds = collect(model, val_frames, cfg)
    train_sample = [r for r in frames if split_of[r["video"]] == "train"][:: gc["train_step"]]
    train_obj, _ = collect(model, train_sample, cfg)
    say(f"## 5. Recall at the hit rule (conf >= {mc['conf']}, IoU >= {mc['iou']}, one-to-one)\n")
    say("| class | objects | recall | class-agnostic recall | recall small / not small |")
    say("|---|---:|---:|---:|---|")
    for c in classes:
        o = [x for x in per_obj if x[2] == c]
        if not o:
            continue
        sm = [x[4] for x in o if x[3] < small_area]
        big = [x[4] for x in o if x[3] >= small_area]
        say(f"| {c} | {len(o)} | {np.mean([x[4] for x in o]):.2f} | "
            f"{np.mean([x[5] for x in o]):.2f} | "
            f"{(f'{np.mean(sm):.2f} (n={len(sm)})' if sm else '-')} / "
            f"{(f'{np.mean(big):.2f} (n={len(big)})' if big else '-')} |")
    say("")
    say(f"Same recall on every {gc['train_step']}th TRAIN frame (seen in training), "
        "to separate 'hard to learn' from 'does not transfer to new videos':\n")
    say("| class | train objects | train recall | val recall |")
    say("|---|---:|---:|---:|")
    for c in classes:
        tr = [x[4] for x in train_obj if x[2] == c]
        va = [x[4] for x in per_obj if x[2] == c]
        say(f"| {c} | {len(tr)} | {np.mean(tr):.2f} | {np.mean(va):.2f} |")
    say("")
    say("Class the model gave to objects it found (class-agnostic match), or 'missed':\n")
    for c in gc["classes"]:
        given = collections.Counter(x[6] or "missed" for x in per_obj if x[2] == c)
        total = sum(given.values())
        say(f"- true **{c}** ({total}): " + ", ".join(
            f"{k} {n / total:.0%}" for k, n in given.most_common()))
    say("")
    for c in gc["classes"]:
        say(f"Per val video, **{c}**:\n")
        per_v = collections.defaultdict(list)
        for x in per_obj:
            if x[2] == c:
                per_v[x[1]].append(x)
        for v, o in sorted(per_v.items()):
            say(f"- `{v}`: {len(o)} objects, recall {np.mean([x[4] for x in o]):.2f}, "
                f"class-agnostic {np.mean([x[5] for x in o]):.2f}, median area "
                f"{np.median([x[3] for x in o]):.0f} px^2")
        say("")

    # 6. draw
    rng = random.Random(cfg["seed"])
    drawn = []
    for c in gc["classes"]:
        cand = sorted({x[0] for x in per_obj if x[2] == c})
        missed = sorted({x[0] for x in per_obj if x[2] == c and not x[4]})
        pool = missed if len(missed) >= gc["images_per_class"] else cand
        for fr in rng.sample(pool, min(gc["images_per_class"], len(pool))):
            path = proc / "images" / fr
            img = cv2.imread(str(path))
            cls, bx = load_labels((proc / "labels" / fr).with_suffix(".txt"), W, H)
            for k, ci in enumerate(cls):
                x1, y1, x2, y2 = (round(v) for v in bx[k])
                cv2.rectangle(img, (x1, y1), (x2, y2), GT_COLOUR, 2)
                cv2.putText(img, classes[ci], (x1, min(y2 + 14, H - 2)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, GT_COLOUR, 1, cv2.LINE_AA)
            for d in preds[str(path)]:
                cv2.rectangle(img, (round(d.x1), round(d.y1)), (round(d.x2), round(d.y2)),
                              PRED_COLOUR, 1)
                org = (round(d.x1), max(round(d.y1) - 4, 12))
                cv2.putText(img, f"{classes[d.cls]} {d.conf:.2f}", org,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, PRED_COLOUR, 1, cv2.LINE_AA)
            name = f"{c}_{fr[:-4]}.jpg"
            cv2.imwrite(str(out / name), img)
            drawn.append(name)
    say("## 6. Drawn val images (green = label, red = prediction with conf >= "
        f"{mc['conf']})\n")
    md += [f"- `outputs/val_diagnosis/{n}`" for n in drawn]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
