"""Inspect, convert and split the Brackish dataset.

Brackish ships 89 AVI videos (1920x1080, 15 fps) and per-frame boxes in 960x540 pixel
coordinates. A frame is named ``<video stem>-NNNN.png`` where NNNN is the 1-based index
of the decoded frame.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_FRAME_RE = re.compile(r"^(?P<video>.+)-(?P<index>\d+)\.(?:png|jpg|txt)$")

INTERPOLATION = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}


@dataclass(frozen=True)
class Box:
    """One labelled object in pixel coordinates (x1, y1) top-left, (x2, y2) bottom-right."""

    frame: str
    object_id: int
    label: str
    x1: float
    y1: float
    x2: float
    y2: float


def parse_frame_name(name: str) -> tuple[str, int]:
    """Split ``'<video>-0042.png'`` into ``('<video>', 42)``."""
    m = _FRAME_RE.match(Path(name).name)
    if not m:
        raise ValueError(f"not a frame name: {name!r}")
    return m.group("video"), int(m.group("index"))


def frame_name(video: str, index: int, digits: int, ext: str) -> str:
    """Build the frame file name for a 1-based frame index."""
    return f"{video}-{index:0{digits}d}{ext}"


def read_aau_csv(path: str | Path) -> list[Box]:
    """Read one AAU annotation CSV (semicolon-separated) into Box records."""
    boxes = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            boxes.append(
                Box(
                    frame=row["Filename"],
                    object_id=int(row["Object ID"]),
                    label=row["Annotation tag"],
                    x1=float(row["Upper left corner X"]),
                    y1=float(row["Upper left corner Y"]),
                    x2=float(row["Lower right corner X"]),
                    y2=float(row["Lower right corner Y"]),
                )
            )
    return boxes


def find_videos(videos_dir: str | Path) -> dict[str, Path]:
    """Map video stem -> path for every .avi under ``videos_dir``."""
    return {p.stem: p for p in sorted(Path(videos_dir).rglob("*.avi"))}


def iter_video_frames(path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (1-based index, BGR frame) for every decoded frame of a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            yield index, frame
    finally:
        cap.release()


def resize_frame(frame: np.ndarray, width: int, height: int, interpolation: str) -> np.ndarray:
    """Resize a frame to (width, height) unless it already has that size."""
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=INTERPOLATION[interpolation])


def box_foreground_scores(
    foreground: np.ndarray,
    boxes_by_index: dict[int, list[tuple[float, float, float, float]]],
    offsets: range,
    scale: float = 1.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Mean foreground inside each box when the box is placed on frame ``index + offset``.

    ``foreground`` has shape (n_frames, H, W) and holds frame 1 at position 0.
    ``boxes_by_index`` maps 1-based frame index -> boxes (x1, y1, x2, y2) in annotation pixel
    coordinates; ``scale`` maps them onto ``foreground``.
    Returns (scores of shape (n_kept, len(offsets)), kept) where ``kept`` lists the
    (frame index, position in that frame's box list) of each scored box. Boxes whose shifted
    frames fall outside the video, or that are empty after clipping, are skipped.
    If frame numbers line up, offset 0 scores highest for moving objects.
    """
    n, h, w = foreground.shape
    rows: list[list[float]] = []
    kept: list[tuple[int, int]] = []
    for index, boxes in sorted(boxes_by_index.items()):
        positions = [index - 1 + o for o in offsets]
        if min(positions) < 0 or max(positions) >= n:
            continue
        for j, (x1, y1, x2, y2) in enumerate(boxes):
            c1, r1 = max(int(np.floor(x1 * scale)), 0), max(int(np.floor(y1 * scale)), 0)
            c2, r2 = min(int(np.ceil(x2 * scale)), w), min(int(np.ceil(y2 * scale)), h)
            if c2 <= c1 or r2 <= r1:
                continue
            rows.append([float(foreground[p, r1:r2, c1:c2].mean()) for p in positions])
            kept.append((index, j))
    return np.array(rows, dtype=np.float64).reshape(-1, len(offsets)), kept


# ---------------------------------------------------------------- YOLO conversion


def clip_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float] | None:
    """Clip a pixel box to the image; return None if nothing of it is left."""
    x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
    y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def xyxy_to_yolo(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float]:
    """Pixel corners -> normalised (x_center, y_center, w, h) as used by YOLO labels."""
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)


def yolo_to_xyxy(
    xc: float, yc: float, w: float, h: float, width: int, height: int
) -> tuple[float, float, float, float]:
    """Normalised (x_center, y_center, w, h) -> pixel corners (x1, y1, x2, y2)."""
    return (
        (xc - w / 2) * width,
        (yc - h / 2) * height,
        (xc + w / 2) * width,
        (yc + h / 2) * height,
    )


def yolo_label_lines(
    boxes: list[Box], class_names: list[str], width: int, height: int
) -> tuple[list[str], int]:
    """YOLO label lines for one frame's boxes, clipped to the image.

    Returns (lines, n_dropped) where n_dropped counts boxes with nothing inside the image.
    """
    class_id = {name: i for i, name in enumerate(class_names)}
    lines, dropped = [], 0
    for b in boxes:
        clipped = clip_box(b.x1, b.y1, b.x2, b.y2, width, height)
        if clipped is None:
            dropped += 1
            continue
        xc, yc, w, h = xyxy_to_yolo(*clipped, width, height)
        lines.append(f"{class_id[b.label]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines, dropped


# ---------------------------------------------------------------- split by video

SPLITS = ("train", "val", "test")


def _split_cost(
    assign: np.ndarray,
    frames: np.ndarray,
    class_boxes: np.ndarray,
    targets: np.ndarray,
    class_weight: float,
) -> float:
    """Cost of a video->split assignment.

    A class missing from a split costs one full unit (dominates). Then the frame-share
    error, plus ``class_weight`` times the mean per-class box-share error.
    """
    cost = 0.0
    total = frames.sum()
    class_total = class_boxes.sum(axis=0)
    possible = class_total > 0
    for s in range(len(targets)):
        members = assign == s
        if not members.any():
            return float("inf")
        cost += abs(frames[members].sum() / total - targets[s])
        in_split = class_boxes[members].sum(axis=0)
        cost += float((possible & (in_split == 0)).sum())
        if possible.any():
            share = in_split[possible] / class_total[possible]
            cost += class_weight * float(np.abs(share - targets[s]).mean())
    return cost


def split_videos(
    video_frames: dict[str, int],
    video_class_boxes: dict[str, Mapping[str, int]],
    fractions: dict[str, float],
    trials: int,
    seed: int,
    class_weight: float = 0.0,
) -> dict[str, list[str]]:
    """Assign whole videos to train/val/test, close to ``fractions`` of frames.

    ``video_class_boxes`` maps video -> {class: number of boxes}. Tries ``trials`` seeded
    random assignments, keeps the one with every class in every split where possible and
    the lowest frame-share (+ ``class_weight`` x per-class box-share) error, then improves
    it by moving single videos while that lowers the cost. No video is ever split.
    """
    videos = sorted(video_frames)
    classes = sorted({c for d in video_class_boxes.values() for c, n in d.items() if n > 0})
    frames = np.array([video_frames[v] for v in videos], dtype=float)
    presence = np.array(
        [[video_class_boxes.get(v, {}).get(c, 0) for c in classes] for v in videos], dtype=float
    ).reshape(len(videos), len(classes))
    targets = np.array([fractions[s] for s in SPLITS], dtype=float)
    targets = targets / targets.sum()
    rng = np.random.default_rng(seed)
    best, best_cost = None, float("inf")
    for _ in range(trials):
        assign = rng.choice(len(SPLITS), size=len(videos), p=targets)
        cost = _split_cost(assign, frames, presence, targets, class_weight)
        if cost < best_cost:
            best, best_cost = assign, cost
    if best is None:
        raise ValueError("no valid split found: too few videos for three non-empty splits")
    improved = True
    while improved:  # local search: move one video to another split if that helps
        improved = False
        for i in range(len(videos)):
            for s in range(len(SPLITS)):
                if s == best[i]:
                    continue
                trial = best.copy()
                trial[i] = s
                cost = _split_cost(trial, frames, presence, targets, class_weight)
                if cost < best_cost - 1e-12:
                    best, best_cost, improved = trial, cost, True
    return {s: [v for v, a in zip(videos, best, strict=True) if a == i]
            for i, s in enumerate(SPLITS)}


def check_disjoint(splits: dict[str, list[str]]) -> None:
    """Raise if any video appears in more than one split, or twice in one split."""
    seen: dict[str, str] = {}
    for name, videos in splits.items():
        for v in videos:
            if v in seen:
                raise ValueError(f"video {v} appears in {seen[v]} and {name}")
            seen[v] = name
