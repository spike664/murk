"""Step 3.3: convert AAU boxes to YOLO label files and check the conversion on real boxes.

Writes data/processed/labels/<frame>.txt (empty file for frames without boxes).
Usage: python scripts/05_convert_labels.py
"""

from __future__ import annotations

import collections
import csv
import random

import murk
from murk.data import clip_box, read_aau_csv, yolo_label_lines, yolo_to_xyxy

N_ROUNDTRIP_SAMPLES = 2000
ROUNDTRIP_TOLERANCE_PX = 0.01  # labels are written with 6 decimals of normalised coordinates


def main() -> None:
    cfg = murk.load_config()
    dc = cfg["data"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    proc = murk.PROJECT_ROOT / cfg["paths"]["processed"]
    W, H, classes = dc["frame_width"], dc["frame_height"], dc["class_names"]
    label_dir = proc / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    with open(proc / "frames.csv", encoding="utf-8") as f:
        frames = [r["frame"] for r in csv.DictReader(f)]
    boxes = []
    for name in dc["annotation_csvs"]:
        boxes += read_aau_csv(root / dc["annotations_dir"] / name)
    by_frame = collections.defaultdict(list)
    for b in boxes:
        by_frame[b.frame].append(b)

    written = dropped = 0
    for frame in frames:
        lines, n_drop = yolo_label_lines(by_frame.get(frame, []), classes, W, H)
        (label_dir / frame).with_suffix(".txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += len(lines)
        dropped += n_drop
    print(f"Wrote {len(frames)} label files, {written} boxes; dropped {dropped} boxes "
          f"with nothing inside the image")

    # Round trip on real boxes: AAU (clipped) -> YOLO file -> pixels must match.
    rng = random.Random(cfg["seed"])
    sample_frames = rng.sample(sorted(by_frame), min(N_ROUNDTRIP_SAMPLES, len(by_frame)))
    worst, n_checked = 0.0, 0
    for frame in sample_frames:
        expected = [(classes.index(b.label), clip_box(b.x1, b.y1, b.x2, b.y2, W, H))
                    for b in by_frame[frame]]
        expected = [(c, bx) for c, bx in expected if bx is not None]
        got = (label_dir / frame).with_suffix(".txt").read_text().split("\n")
        got = [ln.split() for ln in got if ln.strip()]
        assert len(got) == len(expected), frame
        for (c, bx), parts in zip(expected, got, strict=True):
            assert int(parts[0]) == c, frame
            back = yolo_to_xyxy(*map(float, parts[1:]), W, H)
            worst = max(worst, max(abs(a - e) for a, e in zip(back, bx, strict=True)))
            n_checked += 1
    print(f"Round trip on {n_checked} real boxes from {len(sample_frames)} frames: "
          f"max corner error {worst:.4f} px (tolerance {ROUNDTRIP_TOLERANCE_PX})")
    if worst > ROUNDTRIP_TOLERANCE_PX:
        raise SystemExit("round-trip error too large")


if __name__ == "__main__":
    main()
