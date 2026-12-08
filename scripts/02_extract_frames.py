"""Step 3.1b: decode every video and save the listed (labelled) frames at annotation size.

Frame NNNN is the NNNN-th decoded frame (1-based), downscaled 1920x1080 -> 960x540.
Writes data/processed/images/<video>-NNNN.png and data/processed/frames.csv.
Existing images are skipped, so the script can resume.

Usage: python scripts/02_extract_frames.py
"""

from __future__ import annotations

import csv

import cv2
from tqdm import tqdm

import murk
from murk.data import find_videos, frame_name, iter_video_frames, parse_frame_name, resize_frame


def main() -> None:
    cfg = murk.load_config()
    dc = cfg["data"]
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    out_dir = murk.PROJECT_ROOT / cfg["paths"]["processed"] / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    listed: set[str] = set()
    for name in dc["shipped_frame_lists"]:
        listed.update((root / name).read_text().split())
    videos = find_videos(root / dc["videos_dir"])
    wanted_per_video: dict[str, set[int]] = {}
    for f in listed:
        v, i = parse_frame_name(f)
        wanted_per_video.setdefault(v, set()).add(i)

    rows = []
    for video, path in tqdm(videos.items(), desc="videos"):
        wanted = wanted_per_video.get(video, set())
        for index, frame in iter_video_frames(path):
            if index not in wanted:
                continue
            name = frame_name(video, index, dc["frame_index_digits"], dc["image_ext"])
            target = out_dir / name
            if not target.exists():
                small = resize_frame(frame, dc["frame_width"], dc["frame_height"],
                                     dc["resize_interpolation"])
                if not cv2.imwrite(str(target), small):
                    raise OSError(f"failed to write {target}")
            rows.append({"frame": name, "video": video, "index": index,
                         "video_folder": path.parent.name})
        missing = wanted - {r["index"] for r in rows if r["video"] == video}
        if missing:
            raise RuntimeError(f"{video}: listed frames not in video: {sorted(missing)[:5]}")

    manifest = murk.PROJECT_ROOT / cfg["paths"]["processed"] / "frames.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} frames from {len(videos)} videos to {out_dir}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
