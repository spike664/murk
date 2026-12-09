"""Murk demo: degrade an underwater frame with murk and blur and watch the detector.

Run:  streamlit run app.py
"""

from __future__ import annotations

import collections
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import murk
from murk import plot
from murk.analyze import class_eligibility
from murk.data import parse_frame_name
from murk.degrade import k_bgr_from_rgb
from murk.demo import (
    count_hits,
    decode_upload,
    degrade_image,
    failure_grid,
    list_test_frames,
    missing_inputs,
    predict,
    resolve_device,
)
from murk.draw import render
from murk.pipeline import load_gt, read_csv
from murk.search import s_values

POOLED = "all classes pooled (dominated by small_fish)"


@st.cache_resource(show_spinner="Loading the detector ...")
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_data(show_spinner=False)
def load_rows(path: str) -> list[dict]:
    return read_csv(Path(path))


@st.cache_data(show_spinner=False)
def load_labels(_cfg_key: str) -> dict:
    return dict(load_gt(murk.load_config()))


def failure_map(grid, s_grid, sigmas, s, sigma, title):
    fig, ax = plt.subplots(figsize=(7, 2.6), constrained_layout=True)
    step = s_grid[1] - s_grid[0]
    im = ax.imshow(grid, aspect="auto", origin="lower", vmin=0, vmax=1,
                   cmap=LinearSegmentedColormap.from_list("blues", plot.SEQ_BLUES),
                   extent=(-step / 2, s_grid[-1] + step / 2, -0.5, len(sigmas) - 0.5),
                   interpolation="nearest")
    # sigma rows are 0, 2, 4, ...: place the marker on the same index scale
    y = np.interp(sigma, sigmas, np.arange(len(sigmas)))
    ax.plot([s], [y], marker="o", ms=11, mfc="none", mec=plot.TEXT, mew=2.5)
    ax.plot([s], [y], marker="o", ms=11, mfc="none", mec="white", mew=1)
    ax.set_yticks(range(len(sigmas)), [f"{v:g}" for v in sigmas])
    ax.set_xlabel(plot.S_LABEL)
    ax.set_ylabel(plot.SIGMA_LABEL)
    ax.set_title(title, loc="left", fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="share still detected")
    return fig


def main() -> None:
    st.set_page_config(page_title="Murk", layout="wide")
    cfg = murk.load_config()
    root = murk.PROJECT_ROOT
    dc, mc, dm = cfg["data"], cfg["match"], cfg["demo"]
    classes = dc["class_names"]
    plot.style()

    st.title("Murk: how much murk and blur before the detector misses an animal?")
    st.caption("Murk strength s is in simulator units; blur sigma in px at the original "
               "1920x1080 video size. Green = labelled box, red = detections with confidence "
               f">= {mc['conf']}. A labelled object counts as found if a detection of the right "
               f"class overlaps it with IoU >= {mc['iou']}. Test frames: Brackish Dataset "
               "(Pedersen et al., CVPRW 2019), CC BY-SA 4.0.")

    missing = missing_inputs(root, cfg)
    for msg in missing.values():
        st.warning(msg)

    # ---------------------------------------------------------------- inputs
    frames = list_test_frames(root, cfg)
    with st.sidebar:
        st.header("Image")
        sources = (["Test frame"] if frames else []) + ["Upload an image"]
        source = st.radio("Source", sources)
        image, boxes, cls_ids, name = None, [], [], ""
        if source == "Test frame":
            name = st.selectbox(f"Test frame ({len(frames)})", frames,
                                format_func=lambda f: f"{parse_frame_name(f)[0][:19]} "
                                                      f"#{parse_frame_name(f)[1]}")
            image = cv2.imread(str(root / cfg["paths"]["processed"] / "images" / name))
            gt = load_labels("default")
            objs = gt.get(name, [])
            boxes = [o[2] for o in objs]
            cls_ids = [classes.index(o[1]) for o in objs]
        else:
            up = st.file_uploader("PNG or JPEG", type=["png", "jpg", "jpeg"])
            if up is not None:
                image = decode_upload(up.getvalue(), dm["max_upload_side"])
                if image is None:
                    st.error("That file could not be read as an image.")
                name = up.name
        st.header("Degradation")
        s = st.slider("Murk strength s (simulator units)", 0.0, float(cfg["degrade"]["s_max"]),
                      float(dm["default_s"]), float(dm["s_step"]))
        sigma = st.slider("Blur sigma (px at 1920x1080)", 0.0,
                          float(cfg["degrade"]["sigma_max"]), float(dm["default_sigma"]),
                          float(dm["sigma_step"]))

    if image is None:
        st.info("Pick a test frame or upload an image in the sidebar.")
        st.stop()

    # ---------------------------------------------------------------- images
    k_bgr = k_bgr_from_rgb(cfg["degrade"]["k_rgb"])
    degraded = degrade_image(image, s, sigma, k_bgr, boxes, cfg["experiment"]["original_width"])
    dets_a, dets_b = [], []
    if "weights" not in missing:
        model = load_model(str(root / cfg["paths"]["weights"] / "best.pt"))
        device = resolve_device(dm["device"])
        dets_a = predict(model, image, cfg["train"]["imgsz"], cfg["experiment"]["predict_conf"],
                         device)
        dets_b = predict(model, degraded, cfg["train"]["imgsz"],
                         cfg["experiment"]["predict_conf"], device)
    h, w = image.shape[:2]
    size = (dm["view_width"], round(dm["view_width"] * h / w))
    c1, c2 = st.columns(2)
    for col, img, dets, label in ((c1, image, dets_a, "Original"),
                                  (c2, degraded, dets_b, f"Degraded: s = {s:.2f}, "
                                                         f"sigma = {sigma:g} px")):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        col.image(render(rgb, dets, classes, mc["conf"], boxes, size=size), caption=label,
                  width="stretch")
        n_det = sum(d.conf >= mc["conf"] for d in dets)
        if "weights" in missing:
            col.write("No detections (weights missing).")
        elif boxes:
            hits = count_hits(boxes, cls_ids, dets, mc["conf"], mc["iou"])
            col.write(f"{n_det} detections; {hits} of {len(boxes)} labelled objects found.")
        else:
            col.write(f"{n_det} detections (no labels for this image).")

    # ---------------------------------------------------------------- failure map
    st.subheader("Failure map (test-set results), with your setting marked")
    if "results" in missing:
        st.info("Failure map unavailable: results are missing (see the message above).")
        return
    rows = load_rows(str(root / cfg["paths"]["results"] / "breaking_points.csv"))
    clean_path = root / cfg["paths"]["results"] / "clean_objects.csv"
    clean = read_csv(clean_path) if clean_path.exists() else []
    rc = cfg["report"]
    elig = class_eligibility([(o["cls"], o["video"], int(o["object_id"])) for o in clean
                              if int(o["clean_found"])], classes, rc["min_found_objects"],
                             rc["min_videos"])
    reported = [c for c in classes if elig[c].eligible]
    group = st.selectbox("Objects", reported + [POOLED])
    members = set(classes) if group == POOLED else {group}
    sigmas = [float(v) for v in cfg["search"]["blur_levels"]]
    s_grid = s_values(cfg["degrade"]["s_max"], cfg["search"]["grid_s_step"])
    grid = failure_grid(rows, members, sigmas, s_grid)
    if grid is None:
        st.info(f"No results for {group}.")
        return
    sel = [r for r in rows if r["cls"] in members and float(r["sigma"]) == sigmas[0]]
    tracks = {(r["video"], r["object_id"]) for r in sel}
    videos = collections.Counter(r["video"] for r in sel)
    st.pyplot(failure_map(grid, s_grid, sigmas, s, sigma,
                          f"{group}: {len(sel)} boxes, {len(tracks)} animals, {len(videos)} "
                          "videos found in clean test frames"))
    st.caption("Share of objects (found in the clean frame) still detected at each murk and blur "
               "level. Results come from a few animals and videos and differ between videos; "
               "the map is measured at blur 0, 2, 4, 6 and 8 px, so for other blur values the "
               "marker sits between rows.")


main()
