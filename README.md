# Murk

Murk measures how much simulated murk and blur an underwater object detector can take before
it misses an animal. For every animal the detector finds in an untouched video frame, Murk
adds murk step by step, at five blur levels, and records the strength at which the animal is
lost: its **breaking point**. The results are summarised as a failure map, checked for
sensitivity, and explored in an interactive demo.

It runs on the [Brackish dataset](https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset)
(underwater video from a fixed camera in brackish water) with a YOLO11n detector fine-tuned on
it. Murk is a focused engineering project, not new research, and the simulator is **not
validated** against measured water conditions: murk strength is in simulator units, not
metres or turbidity units.

![Failure map](results/figures/failure_map.png)

*Share of animals still detected (colour) by murk strength (x, simulator units) and blur
(y, px at 1920x1080), for the three classes with enough data and for all classes pooled
(dominated by small_fish). Figure: `scripts/15_analysis.py`.*

## What it does

1. **Degrades a frame.** Murk blends each pixel towards the water colour,
   `I = J*t + B*(1 - t)` with `t = exp(-k_c * s)`, in linear RGB with chosen (not measured)
   per-channel attenuation (red 1.0, green 0.7, blue 0.6), then applies a Gaussian blur.
   `B` is the median colour of the frame outside the labelled animals.
2. **Detects only what was there to begin with.** Only animals found in the untouched frame
   are searched. The hit rule: right class, confidence >= 0.25, IoU >= 0.5, one detection per
   animal.
3. **Searches for the breaking point** of each animal at blur 0, 2, 4, 6 and 8 px: a coarse scan
   of murk strength `s` in steps of 0.25, then bisection to 0.05. One detector call on a
   degraded frame serves every animal in it.
4. **Summarises** with medians over all animals (lost with no murk counts as 0, still found at
   the maximum `s = 3` counts as above 3), per-video values, and bootstrap intervals over videos.

## Key findings

All results are on the test split: 12 videos that were not used for training or model
selection. The breaking-point run used every 5th frame (374 frames, 12 videos): 537 of
1,142 labelled boxes were found in the untouched frames and searched. Counts are given as
boxes / animals (distinct object tracks) / videos.

A class is reported only if at least 30 boxes from at least 3 videos are found in the
untouched frames (rule fixed before the test set was used). Three classes pass: **fish
(75 boxes, 3 animals, 3 videos)**, **crab (77 boxes, 6 animals, 4 videos)** and **starfish
(89 boxes, 4 animals, 4 videos)**. Too few to conclude: small_fish (284 boxes, 34 animals,
2 videos), jellyfish (9 boxes, 2 animals, 2 videos) and shrimp (3 boxes, 1 animal, 1 video).
**Every finding below rests on 3-6 animals in 3-4 videos.**

1. **Blur sharply reduces how much murk crab and starfish survive, in the pooled medians.**
   Median breaking point from blur 0 to blur 8: crab (6 animals, 4 videos) 1.09 → 0.00,
   starfish (4 animals, 4 videos) 1.56 → 0.00, fish (3 animals, 3 videos) 1.19 → 0.97. With
   blur 8 and no murk at all, 95% of crab boxes, 60% of starfish boxes and 21% of fish boxes
   are already lost.
2. **The videos disagree, so these are not general statements about a class.** Fish (3
   videos): the per-video median at blur 0 ranges from 0.47 to 1.81, and from blur 0 to blur 8
   it changes by -0.47 to +0.78 depending on the video. Starfish (4 videos): 0.03 to 1.59 at
   blur 0. Pooled medians are driven mostly by the video with the most boxes. With 3-4 videos,
   the 95% bootstrap intervals are unreliable; `results/analysis.md` lists each video's value.
3. **Box size and class cannot be separated.** 91% of fish boxes are in the largest third of
   box sizes, while 95% of crab and 97% of starfish boxes are in the smallest third. Why fish
   are less affected by blur in the pooled medians (size, class, or something else about
   these few animals and videos) cannot be told from this data.
4. **"Lost" means different things for different classes.** At the breaking point, crab
   (6 animals, 4 videos) has no detection nearby in 100% of cases and starfish (4 animals,
   4 videos) in 97%. Fish (3 animals, 3 videos) mostly stay detected but are given another
   class (42%) or a box that drifts off the animal (25%); only 33% have no detection nearby.
5. **The confidence threshold changes little.** Rerunning the same 374 frames with the hit-rule
   confidence at 0.15 or 0.40 moves the class medians by at most +0.04 (at 0.15) and -0.10
   (at 0.40), over fish, crab and starfish at all blur levels (all animals each run finds in
   the untouched frames).
6. **The detector is weak on some classes even without degradation.** On all 2,208 test frames
   (12 videos): mAP50 0.502 overall; fish 0.909, starfish 0.579, crab 0.206, shrimp 0.069.
   Breaking points cover only animals found in the untouched frame; for weak classes these are
   probably the easiest ones.
7. **The search is efficient and close to an exhaustive grid.** On 50 pilot frames (375
   animal/blur pairs), coarse scan + bisection needed 28.5% of the detector calls of a grid with
   step 0.05, gave the same outcome for 99.7% of pairs, and 95.2% of breaking points were within
   0.10. It disagrees mainly for animals that flicker (lost, then found again with more murk),
   where it can report too late a breaking point.
8. **A rough real-water check is inconclusive.** Splitting untouched test frames by background
   contrast, recall rose with contrast for crab (0.06, 0.27, 0.57) but fell for starfish (1.00,
   0.76, 0.07). The contrast groups mostly separate different videos, so this is not a
   validation of the simulator (`results/contrast_check.md`).

## Install

Tested on Windows 11 with Python 3.12 and an NVIDIA RTX 5060 laptop GPU (CUDA 12.8).
Training needs a CUDA GPU; the tests and the demo also run on CPU (the demo is slower).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # includes PyTorch 2.11 + CUDA 12.8 (about 3 GB)
pip install -e . --no-deps
pytest                            # runs without the dataset or a GPU
ruff check .
```

## Reproduce

All settings are in `configs/default.yaml` (seeds fixed). Download the Brackish dataset from
Kaggle and unpack it into `data/brackish/` so that `data/brackish/annotations/annotations_AAU/`
and `data/brackish/dataset/videos/` exist. Then run, in order:

| Step | Script | Output |
|---|---|---|
| Inspect data | `scripts/01_inspect_data.py` | `outputs/inspect_data.txt` |
| Extract frames (960x540 PNG, 4.6 GB) | `scripts/02_extract_frames.py` | `data/processed/images/` |
| Check frame/label alignment | `scripts/03_check_alignment.py` | `outputs/alignment_check.txt` |
| Data report | `scripts/04_data_report.py` | `results/data_report.md` |
| Labels to YOLO format | `scripts/05_convert_labels.py` | `data/processed/labels/` |
| Split by video | `scripts/06_split_videos.py` | `results/splits/` |
| Train YOLO11n (about 70 min on the GPU above) | `scripts/09_train.py` | `weights/best.pt` |
| Evaluate once on test | `scripts/11_eval_test.py` | `results/clean_metrics.csv` |
| Pilot, then grid check | `scripts/12_breaking_points.py --pilot`, `scripts/13_grid_check.py` | `results/grid_vs_bisection.md` |
| Breaking points (about 25 min) | `scripts/12_breaking_points.py` | `results/breaking_points.csv` |
| Sensitivity (about 25 min each) | `scripts/12_breaking_points.py --setting conf015` (and `conf040`, `equal_k`), `scripts/14_sensitivity.py` | `results/sensitivity.md` |
| Analysis and figures | `scripts/15_analysis.py`, `16_gallery.py`, `17_loss_reasons.py`, `18_contrast_check.py` | `results/analysis.md`, `results/figures/` |

Optional helpers: `07_draw_boxes.py` and `08_neighbour_frames.py` (visual label checks),
`10_diagnose_val.py` (weak-class diagnosis on val), `19_compare_runs.py` (rerun check),
`20_review_checks.py` (leakage, colour order, coordinate and IoU checks; see `docs/REVIEW.md`).

Detections can change slightly with the number of images predicted together (GPU numerics),
so exact reproduction needs the same batching as the scripts; on another GPU or driver,
small differences are possible.

**Demo:** `streamlit run app.py --server.address localhost`, then pick a test frame or upload
an image and move the murk and blur sliders.

## Results

| File | Contents |
|---|---|
| `results/clean_metrics.csv` | Detector on untouched test frames (precision, recall, mAP) |
| `results/breaking_points.csv` | One row per animal per blur level |
| `results/clean_objects.csv` | Every labelled box in the sampled frames, found or not |
| `results/analysis.md`, `class_summary.csv`, `size_summary.csv` | Per-class and per-video results, size check |
| `results/loss_reasons.md` | What "lost" means at each breaking point |
| `results/sensitivity.md` | Confidence 0.15 / 0.40 and equal attenuation per channel |
| `results/grid_vs_bisection.md` | Search check against an exhaustive grid |
| `results/contrast_check.md` | Rough real-water check |
| `results/data_report.md` | Data checks, label issues, limitations |
| `results/figures/` | Figures, each regenerated by the script named in `results/analysis.md` |

## Limitations

- The simulation is not validated against measured water conditions. Attenuation values are
  chosen, not measured, and results are in simulator units.
- No distance modelling: the original frames already contain real water, and murk is added
  uniformly.
- One dataset and one detector. The test set has few distinct animals (3-6 per reported
  class) and few videos (3-4), so per-class results describe these animals, not the classes.
- Only animals found in the untouched frame are searched; weak classes are represented by
  their easiest animals.
- Box size and class are confounded, and "lost" is a different failure for fish (wrong class
  or drifting box) than for crab and starfish (no detection).
- The bisection search assumes an animal stays lost once lost. It can overstate breaking
  points for animals that flicker and undercounts such cases.
- The labels have some issues (possibly unlabelled animals, one possibly wrong class, faint
  boxes); see `results/data_report.md`.

## Related work

- NRTK, general robustness testing and performance boundaries: https://github.com/Kitware/nrtk
- YOLO underwater robustness study: https://arxiv.org/html/2509.17561v1
- Underwater perception under degradation: https://arxiv.org/html/2608.19710
- Stress testing LiDAR perception in bad weather: https://arxiv.org/pdf/2203.14155
- Akkaynak and Treibitz, a revised underwater image formation model (CVPR 2018):
  https://openaccess.thecvf.com/content_cvpr_2018/papers/Akkaynak_A_Revised_Underwater_CVPR_2018_paper.pdf
- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/

## Credits and licence

- **Dataset:** Brackish Dataset, M. Pedersen, J. Bruslund Haurum, R. Gade, T. B. Moeslund and
  N. Madsen, "Detection of Marine Animals in a New Underwater Dataset with Varying
  Visibility", CVPR Workshops 2019
  ([paper](http://openaccess.thecvf.com/content_CVPRW_2019/papers/AAMVEM/Pedersen_Detection_of_Marine_Animals_in_a_New_Underwater_Dataset_with_CVPRW_2019_paper.pdf)),
  licensed CC BY-SA 4.0. The dataset itself is not included in this repository.
- **Derived data:** files in `results/` derived from the dataset's images and annotations,
  including `results/figures/gallery.png` (degraded crops of dataset frames), are shared under
  CC BY-SA 4.0 with the attribution above.
- **Detector:** Ultralytics YOLO11 (AGPL-3.0). Trained weights are not included.
- **Code:** GNU Affero General Public License v3.0 (`LICENSE`), compatible with Ultralytics'
  AGPL-3.0.
