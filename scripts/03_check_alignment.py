"""Step 3.1c: prove that frame numbers line up with the annotations.

For each video: decode all frames (grey, reduced size), build a median background, and measure
the mean |frame - background| inside every labelled box on frames index-3 .. index+3.
Moving animals stand out from the background only on the frame they were labelled on,
so if numbering is right, offset 0 should score highest.

Usage: python scripts/03_check_alignment.py
Writes outputs/alignment_check.txt.
"""

from __future__ import annotations

import collections

import cv2
import numpy as np
from tqdm import tqdm

import murk
from murk.data import (
    box_foreground_scores,
    find_videos,
    iter_video_frames,
    parse_frame_name,
    read_aau_csv,
)


def main() -> None:
    cfg = murk.load_config()
    dc = cfg["data"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    k = dc["alignment_offsets"]
    offsets = range(-k, k + 1)
    scale = dc["alignment_scale"]
    size = (round(dc["frame_width"] * scale), round(dc["frame_height"] * scale))

    boxes = []
    for name in dc["annotation_csvs"]:
        boxes += read_aau_csv(root / dc["annotations_dir"] / name)
    by_video: dict[str, dict[int, list]] = collections.defaultdict(dict)
    label_of: dict[str, dict[int, list]] = collections.defaultdict(dict)
    for b in boxes:
        if (b.x2 - b.x1) * (b.y2 - b.y1) < dc["alignment_min_box_area"]:
            continue
        v, i = parse_frame_name(b.frame)
        by_video[v].setdefault(i, []).append((b.x1, b.y1, b.x2, b.y2))
        label_of[v].setdefault(i, []).append(b.label)

    all_scores, all_labels = [], []
    for video, path in tqdm(find_videos(root / dc["videos_dir"]).items(), desc="videos"):
        grey = []
        for _, frame in iter_video_frames(path):
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            grey.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        stack = np.stack(grey).astype(np.float32)
        background = np.median(stack[:: dc["alignment_background_step"]], axis=0)
        fg = np.abs(stack - background)
        scores, kept = box_foreground_scores(fg, by_video[video], offsets, scale=scale)
        all_labels += [label_of[video][i][j] for i, j in kept]
        all_scores.append(scores)

    scores = np.concatenate(all_scores)
    labels = np.array(all_labels)
    lines = [f"Boxes checked: {len(scores)} (area >= {dc['alignment_min_box_area']} px^2)",
             "offset: " + " ".join(f"{o:+d}".rjust(7) for o in offsets)]

    def row(name: str, s: np.ndarray) -> None:
        mean = s.mean(axis=0)
        best = collections.Counter(np.argmax(s, axis=1))
        share0 = best[k] / len(s)
        lines.append(f"{name:<10} n={len(s):>6}  mean |fg|: "
                     + " ".join(f"{m:7.2f}" for m in mean)
                     + f"   argmax at 0: {share0:.1%}")

    row("all", scores)
    for lab in sorted(set(labels)):
        row(lab, scores[labels == lab])
    best_offset = list(offsets)[int(np.argmax(scores.mean(axis=0)))]
    lines.append(f"Offset with the highest mean foreground: {best_offset:+d}")
    text = "\n".join(lines)
    print(text)
    out = murk.PROJECT_ROOT / cfg["paths"]["outputs"] / "alignment_check.txt"
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
