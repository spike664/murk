"""Summaries and statistics of breaking points.

Reporting rule (configs/default.yaml, ``report``): a class's breaking points are reported
only if enough of its objects were found in the clean frames, from enough videos.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassCounts:
    """Clean-detected objects of one class and whether the reporting rule is met."""

    cls: str
    boxes: int     # found objects, one per frame they appear in
    tracks: int    # distinct (video, object ID) pairs among them
    videos: int
    eligible: bool


def class_eligibility(
    found: Iterable[tuple[str, str, int]],
    classes: Sequence[str],
    min_objects: int,
    min_videos: int,
) -> dict[str, ClassCounts]:
    """Apply the reporting rule.

    ``found`` holds one (class, video, object_id) tuple per object found in a clean frame.
    A class is eligible if it has at least ``min_objects`` found objects (boxes) from at
    least ``min_videos`` videos. Every class in ``classes`` gets an entry, even with 0 found.
    """
    boxes: dict[str, int] = {c: 0 for c in classes}
    tracks: dict[str, set] = {c: set() for c in classes}
    videos: dict[str, set] = {c: set() for c in classes}
    for cls, video, object_id in found:
        if cls not in boxes:
            raise ValueError(f"unknown class {cls!r}")
        boxes[cls] += 1
        tracks[cls].add((video, object_id))
        videos[cls].add(video)
    return {
        c: ClassCounts(c, boxes[c], len(tracks[c]), len(videos[c]),
                       boxes[c] >= min_objects and len(videos[c]) >= min_videos)
        for c in classes
    }


def eligibility_table(counts: dict[str, ClassCounts], min_objects: int, min_videos: int) -> str:
    """Markdown table of the reporting rule per class."""
    lines = [f"Rule: report a class only if >= {min_objects} objects are found clean, "
             f"from >= {min_videos} videos.", "",
             "| class | found objects (boxes) | distinct tracks | videos | breaking points |",
             "|---|---:|---:|---:|---|"]
    for c in counts.values():
        verdict = "reported" if c.eligible else "too few to conclude (counts only)"
        lines.append(f"| {c.cls} | {c.boxes} | {c.tracks} | {c.videos} | {verdict} |")
    return "\n".join(lines)
