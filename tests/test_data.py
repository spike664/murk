"""Tests for murk.data (no dataset or GPU needed)."""

from pathlib import Path

import numpy as np
import pytest

import murk
from murk.data import (
    SPLITS,
    Box,
    box_foreground_scores,
    check_disjoint,
    clip_box,
    frame_name,
    parse_frame_name,
    split_videos,
    xyxy_to_yolo,
    yolo_label_lines,
    yolo_to_xyxy,
)

CFG = murk.load_config()
W, H = CFG["data"]["frame_width"], CFG["data"]["frame_height"]
CLASSES = CFG["data"]["class_names"]


def test_frame_name_roundtrip() -> None:
    v = "2019-02-20_19-01-02to2019-02-20_19-01-13_1"
    name = frame_name(v, 7, CFG["data"]["frame_index_digits"], ".png")
    assert name == f"{v}-0007.png"
    assert parse_frame_name(name) == (v, 7)
    with pytest.raises(ValueError):
        parse_frame_name("no_index.png")


@pytest.mark.parametrize(
    "box",
    [(399, 435, 465, 513), (0, 0, 960, 540), (678.5, 402.25, 871.0, 539.0), (1, 2, 3, 4)],
)
def test_yolo_conversion_both_ways(box: tuple) -> None:
    yolo = xyxy_to_yolo(*box, W, H)
    assert all(0 <= v <= 1 for v in yolo)
    assert np.allclose(yolo_to_xyxy(*yolo, W, H), box, atol=1e-9)


def test_yolo_known_values() -> None:
    # Box (399, 435)-(465, 513) on 960x540: centre (432, 474), size 66x78.
    assert np.allclose(xyxy_to_yolo(399, 435, 465, 513, W, H),
                       (432 / 960, 474 / 540, 66 / 960, 78 / 540))
    assert np.allclose(yolo_to_xyxy(0.5, 0.5, 1.0, 1.0, W, H), (0, 0, W, H))


def test_clip_box() -> None:
    assert clip_box(-1, 10, 50, 600, W, H) == (0, 10, 50, H)
    assert clip_box(10, 545, 50, 610, W, H) is None
    assert clip_box(10, 10, 10, 20, W, H) is None


def test_yolo_label_lines_clip_and_class_ids() -> None:
    boxes = [
        Box("f", 1, "crab", -1, 10, 50, 600),
        Box("f", 2, "starfish", 10, 545, 50, 610),  # fully outside -> dropped
        Box("f", 3, "fish", 100, 100, 200, 150),
    ]
    lines, dropped = yolo_label_lines(boxes, CLASSES, W, H)
    assert dropped == 1
    expected_ids = [str(CLASSES.index("crab")), str(CLASSES.index("fish"))]
    assert [ln.split()[0] for ln in lines] == expected_ids
    xc, yc, w, h = map(float, lines[0].split()[1:])
    assert np.allclose(yolo_to_xyxy(xc, yc, w, h, W, H), (0, 10, 50, H), atol=1e-3)


def _toy_videos(n: int = 60) -> tuple[dict, dict]:
    """n toy videos; each class is in n/6 videos, so 70/15/15 with every class is reachable."""
    rng = np.random.default_rng(0)
    frames = {f"v{i:02d}": int(rng.integers(50, 300)) for i in range(n)}
    classes = {v: {CLASSES[i % len(CLASSES)]: 5, "crab": 3} for i, v in enumerate(frames)}
    return frames, classes


def test_split_videos_disjoint_complete_and_balanced() -> None:
    frames, classes = _toy_videos()
    fr = CFG["data"]["split_fractions"]
    splits = split_videos(frames, classes, fr, trials=2000, seed=0)
    check_disjoint(splits)
    assert sorted(v for s in SPLITS for v in splits[s]) == sorted(frames)
    total = sum(frames.values())
    for s in SPLITS:
        share = sum(frames[v] for v in splits[s]) / total
        assert abs(share - fr[s]) < 0.05
        assert {c for v in splits[s] for c in classes[v]} == set(CLASSES)


def test_split_class_weight_balances_boxes() -> None:
    # One class has most boxes in a few videos; weighting should bring its share near target.
    frames, classes = _toy_videos()
    rng = np.random.default_rng(1)
    for v in frames:
        classes[v]["fish"] = int(rng.integers(0, 400))
    fr = CFG["data"]["split_fractions"]

    def worst_fish_error(splits: dict) -> float:
        total = sum(classes[v]["fish"] for v in frames)
        return max(abs(sum(classes[v]["fish"] for v in splits[s]) / total - fr[s])
                   for s in SPLITS)

    plain = split_videos(frames, classes, fr, 2000, 0, class_weight=0.0)
    weighted = split_videos(frames, classes, fr, 2000, 0, class_weight=1.0)
    check_disjoint(weighted)
    assert worst_fish_error(weighted) <= worst_fish_error(plain)
    assert worst_fish_error(weighted) < 0.05


def test_split_videos_is_deterministic() -> None:
    frames, classes = _toy_videos()
    fr = CFG["data"]["split_fractions"]
    assert split_videos(frames, classes, fr, 500, 1) == split_videos(frames, classes, fr, 500, 1)


def test_check_disjoint_catches_shared_video() -> None:
    with pytest.raises(ValueError):
        check_disjoint({"train": ["a", "b"], "val": ["b"], "test": ["c"]})
    with pytest.raises(ValueError):
        check_disjoint({"train": ["a", "a"], "val": [], "test": []})


def test_saved_split_has_no_video_twice() -> None:
    """The committed video lists (results/splits) must never share a video."""
    split_dir = murk.PROJECT_ROOT / CFG["paths"]["results"] / "splits"
    files = {s: split_dir / f"{s}_videos.txt" for s in SPLITS}
    if not all(Path(f).exists() for f in files.values()):
        pytest.skip("split not created yet (Phase 3.4)")
    splits = {s: Path(f).read_text().split() for s, f in files.items()}
    check_disjoint(splits)
    assert all(splits[s] for s in SPLITS)


def test_box_foreground_scores_peaks_at_true_offset() -> None:
    # A bright square moves 10 px right per frame; frame 3 (1-based) is labelled.
    n, h, w = 7, 40, 100
    fg = np.zeros((n, h, w), np.float32)
    for k in range(n):
        fg[k, 10:20, 10 * k: 10 * k + 10] = 1.0
    labelled = {3: [(20, 10, 30, 20)]}  # where the square is at position 2 (frame 3)
    scores, kept = box_foreground_scores(fg, labelled, range(-2, 3))
    assert kept == [(3, 0)]
    assert np.argmax(scores[0]) == 2  # offset 0
    assert scores[0, 2] == pytest.approx(1.0)
    assert scores[0, 1] == 0 and scores[0, 3] == 0


def test_box_foreground_scores_skips_edges() -> None:
    fg = np.ones((5, 10, 10), np.float32)
    scores, kept = box_foreground_scores(fg, {1: [(0, 0, 5, 5)]}, range(-1, 2))
    assert scores.shape == (0, 3)
    assert kept == []
