"""Step 3.5: draw the converted YOLO boxes on random images, covering every class.

Reads data/processed/labels (so it checks the conversion, not the raw CSV).
Writes outputs/box_check/NN_<class>_<split>_<frame>.jpg
Usage: python scripts/07_draw_boxes.py   (after 06_split_videos.py)
"""

from __future__ import annotations

import collections
import math
import random

import cv2

import murk
from murk.data import SPLITS, parse_frame_name, yolo_to_xyxy

# One distinct BGR colour per class, in class_names order.
COLOURS = [(0, 200, 255), (255, 160, 0), (60, 60, 255), (255, 0, 255), (0, 255, 120), (255, 255, 0)]
FONT_SCALE = 0.5
THICKNESS = 2


def main() -> None:
    cfg = murk.load_config()
    dc = cfg["data"]
    proc = murk.PROJECT_ROOT / cfg["paths"]["processed"]
    classes, W, H = dc["class_names"], dc["frame_width"], dc["frame_height"]
    n_images = dc["box_check_images"]
    out_dir = murk.PROJECT_ROOT / cfg["paths"]["outputs"] / "box_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    split_of = {}
    for s in SPLITS:
        for v in (murk.PROJECT_ROOT / cfg["paths"]["results"] / "splits" / f"{s}_videos.txt"
                  ).read_text().split():
            split_of[v] = s

    labels = {p.stem: [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
              for p in sorted((proc / "labels").glob("*.txt"))}
    frames_with = collections.defaultdict(list)
    for stem, rows in labels.items():
        for c in {int(r[0]) for r in rows}:
            frames_with[c].append(stem)

    rng = random.Random(cfg["seed"])
    per_class = math.ceil(n_images / len(classes))
    chosen: list[tuple[str, str]] = []
    for c in range(len(classes)):
        pool = [f for f in frames_with[c] if f not in {x for x, _ in chosen}]
        chosen += [(f, classes[c]) for f in rng.sample(pool, min(per_class, len(pool)))]
    rng.shuffle(chosen)
    chosen = chosen[:n_images]

    for k, (stem, focus) in enumerate(chosen, 1):
        img = cv2.imread(str(proc / "images" / f"{stem}{dc['image_ext']}"))
        for row in labels[stem]:
            c = int(row[0])
            x1, y1, x2, y2 = (round(v) for v in yolo_to_xyxy(*map(float, row[1:]), W, H))
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOURS[c], THICKNESS)
            cv2.putText(img, classes[c], (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        FONT_SCALE, COLOURS[c], 1, cv2.LINE_AA)
        split = split_of[parse_frame_name(stem + ".png")[0]]
        cv2.imwrite(str(out_dir / f"{k:02d}_{focus}_{split}_{stem}.jpg"), img)
    counts = collections.Counter(f for _, f in chosen)
    print(f"Drew {len(chosen)} images into {out_dir}; chosen for class: {dict(counts)}")


if __name__ == "__main__":
    main()
