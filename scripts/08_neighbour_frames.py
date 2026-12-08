"""Step 3.5b: show labelled boxes on the previous, own and next frame, side by side.

For each given frame and each box of the review class, decodes frames N-1, N, N+1 from the
video (same decode and resize as 02_extract_frames.py) and draws:
  - thick yellow: the box labelled on frame N, at the same place on all three frames
  - thin cyan:    the box the same object ID has on that neighbouring frame, if labelled
Labels are only read, never changed.

Usage: python scripts/08_neighbour_frames.py <frame name> [<frame name> ...]
Writes outputs/neighbour_check/<frame>_obj<ID>.jpg
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

import murk
from murk.data import (
    find_videos,
    frame_name,
    iter_video_frames,
    parse_frame_name,
    read_aau_csv,
    resize_frame,
)

LABELLED = (0, 220, 255)  # BGR yellow
NEIGHBOUR = (255, 255, 0)  # BGR cyan
GAP_PX = 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames", nargs="+", help="frame names, e.g. <video>-0188.png")
    args = ap.parse_args()

    cfg = murk.load_config()
    dc, rc = cfg["data"], cfg["review"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    W, H = dc["frame_width"], dc["frame_height"]
    out_dir = murk.PROJECT_ROOT / cfg["paths"]["outputs"] / "neighbour_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = find_videos(root / dc["videos_dir"])
    boxes = []
    for name in dc["annotation_csvs"]:
        boxes += read_aau_csv(root / dc["annotations_dir"] / name)
    by_key = {(b.frame, b.object_id): b for b in boxes}

    for frame in args.frames:
        frame = frame if frame.endswith(dc["image_ext"]) else frame + dc["image_ext"]
        video, index = parse_frame_name(frame)
        wanted = {index - 1: None, index: None, index + 1: None}
        for i, img in iter_video_frames(videos[video]):
            if i in wanted:
                wanted[i] = resize_frame(img, W, H, dc["resize_interpolation"])
            if i > index + 1:
                break
        targets = [b for b in boxes if b.frame == frame and b.label == rc["label_class"]]
        if not targets:
            print(f"{frame}: no {rc['label_class']} boxes")
        for b in targets:
            m = rc["crop_margin"]
            c1, r1 = max(int(b.x1) - m, 0), max(int(b.y1) - m, 0)
            c2, r2 = min(int(np.ceil(b.x2)) + m, W), min(int(np.ceil(b.y2)) + m, H)
            panels = []
            for i, img in wanted.items():
                if img is None:
                    panel = np.zeros((r2 - r1, c2 - c1, 3), np.uint8)
                    text = f"{i - index:+d}: no frame"
                else:
                    panel = img.copy()
                    name_i = frame_name(video, i, dc["frame_index_digits"], dc["image_ext"])
                    nb = by_key.get((name_i, b.object_id))
                    if nb is not None and i != index:
                        cv2.rectangle(panel, (round(nb.x1), round(nb.y1)),
                                      (round(nb.x2), round(nb.y2)), NEIGHBOUR, 1)
                    cv2.rectangle(panel, (round(b.x1), round(b.y1)), (round(b.x2), round(b.y2)),
                                  LABELLED, 2)
                    panel = panel[r1:r2, c1:c2]
                    own = "labelled frame" if i == index else (
                        "own box shown" if nb is not None else "no box for this ID")
                    text = f"frame {i} ({i - index:+d}) - {own}"
                scale = rc["panel_height"] / panel.shape[0]
                panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                cv2.putText(panel, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                            2, cv2.LINE_AA)
                panels.append(panel)
                panels.append(np.full((panel.shape[0], GAP_PX, 3), 255, np.uint8))
            out = out_dir / f"{frame[:-len(dc['image_ext'])]}_obj{b.object_id}.jpg"
            cv2.imwrite(str(out), np.hstack(panels[:-1]))
            print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
