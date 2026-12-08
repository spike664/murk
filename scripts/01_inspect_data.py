"""Step 3.1a: inspect the raw Brackish folder and print what is actually there.

Usage: python scripts/01_inspect_data.py
Writes outputs/inspect_data.txt (same text as printed).
"""

from __future__ import annotations

import collections
import json

import cv2

import murk
from murk.data import find_videos, parse_frame_name, read_aau_csv


def main() -> None:
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT / cfg["paths"]["raw_data"]
    dc = cfg["data"]
    lines: list[str] = []
    say = lines.append

    say(f"Raw data: {root}")
    dirs = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_dir())
    say("Folders: " + ", ".join(dirs))
    exts = collections.Counter(p.suffix.lower() for p in root.rglob("*") if p.is_file())
    say(f"File types: {dict(sorted(exts.items()))}")

    videos = find_videos(root / dc["videos_dir"])
    folders = collections.Counter(p.parent.name for p in videos.values())
    say(f"Videos: {len(videos)} in folders {dict(folders)}")
    props = collections.Counter()
    frame_counts = {}
    for stem, path in videos.items():
        cap = cv2.VideoCapture(str(path))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        props[(w, h, fps)] += 1
        frame_counts[stem] = n
    total = sum(frame_counts.values())
    say(f"Video (width, height, fps): {dict(props)}; decoded frames total {total}")

    names = (root / "scripts" / "Brackish.names").read_text().split()
    say(f"Class names (Brackish.names): {names}")

    boxes = []
    for name in dc["annotation_csvs"]:
        boxes += read_aau_csv(root / dc["annotations_dir"] / name)
    say(f"AAU CSV boxes: {len(boxes)} on {len({b.frame for b in boxes})} frames; "
        f"labels {dict(collections.Counter(b.label for b in boxes))}")
    say(f"AAU box x range [{min(b.x1 for b in boxes)}, {max(b.x2 for b in boxes)}], "
        f"y range [{min(b.y1 for b in boxes)}, {max(b.y2 for b in boxes)}] -> 960x540 coordinates")

    coco = root / "annotations" / "annotations_COCO"
    n_img = n_ann = 0
    sizes = collections.Counter()
    for split in ("train", "valid", "test"):
        g = json.loads((coco / f"{split}_groundtruth.json").read_text())
        n_img += len(g["images"])
        n_ann += len(g["annotations"])
        sizes.update((i["width"], i["height"]) for i in g["images"])
    say(f"COCO JSON: {n_ann} boxes on {n_img} images; image sizes {dict(sizes)}")

    yolo = list((root / "annotations" / "annotations_YOLO").glob("*.txt"))
    y_lines = [ln for p in yolo for ln in p.read_text().splitlines() if ln.strip()]
    say(f"Shipped YOLO files: {len(yolo)}, non-empty {sum(p.stat().st_size > 0 for p in yolo)}, "
        f"box lines {len(y_lines)}; example line {y_lines[0]!r} (not normalised YOLO; not used)")

    split_videos = {}
    listed = set()
    for name in dc["shipped_frame_lists"]:
        frames = (root / name).read_text().split()
        listed.update(frames)
        split_videos[name] = {parse_frame_name(f)[0] for f in frames}
        say(f"Shipped list {name}: {len(frames)} frames from {len(split_videos[name])} videos")
    shared = set.intersection(*split_videos.values())
    say(f"Videos present in all three shipped lists: {len(shared)} "
        "-> shipped split mixes videos; ignored")
    say(f"Frames listed: {len(listed)}; decoded: {sum(frame_counts.values())}; "
        f"labelled frames not listed: {len({b.frame for b in boxes} - listed)}")
    per_video_max = collections.defaultdict(int)
    for f in listed:
        v, i = parse_frame_name(f)
        per_video_max[v] = max(per_video_max[v], i)
    for v, n in frame_counts.items():
        if per_video_max[v] != n:
            say(f"  {v}: {n} decoded frames but listed frames stop at {per_video_max[v]} "
                f"({n - per_video_max[v]} unlisted, unlabelled frames)")
    yolo_per_video = collections.Counter(parse_frame_name(p.name)[0] for p in yolo)
    match = sum(yolo_per_video[v] == n for v, n in frame_counts.items())
    say(f"Videos whose decoded frame count equals their number of per-frame label files: "
        f"{match}/{len(frame_counts)}")

    text = "\n".join(lines)
    print(text)
    out = murk.PROJECT_ROOT / cfg["paths"]["outputs"] / "inspect_data.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
