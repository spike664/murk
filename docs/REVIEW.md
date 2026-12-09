# Code review: findings and fixes

A sceptical review of Murk's own code, looking for the mistakes that would silently invalidate
the results. Checks marked **[run]** are executed by `scripts/20_review_checks.py` on the real
data (output: one PASS/FAIL line each; all passed on 2026-12-09). The others are code reading
or earlier checks, named where they were done.

## 1. Data leakage

- **Split by video, not by frame [run].** Neighbouring frames are near-copies, so a frame-level
  split would leak test images into training. Train 63, val 14, test 12 videos; no video is
  in two splits. The frame lists in `data/processed/splits/` match the video lists in
  `results/splits/`. `murk.data.check_disjoint` also raises an error at split time.
- **The dataset's own split files are not used.** `data/brackish/{train,valid,test}.txt` split by
  frame (found in Phase 3); they are ignored.
- **Training never sees test [run].** Training validates on val (`split: val` in the run's
  `args.yaml`); early stopping and the choice of `best.pt` use val only.
- **Breaking points use test videos only [run].** All 11 videos with searched objects are
  test videos.

## 2. Test-set use

- **The detector was evaluated on test once.** `scripts/11_eval_test.py` refuses to run if
  `results/clean_metrics.csv` exists.
- **Decided before test was used:** the reporting rule (30 boxes from 3 videos), the hit rule
  (confidence 0.25, IoU 0.5), the attenuation values, the search settings and the sensitivity
  settings.
- **Finding: one choice was made after looking at test frames.** The frame step was changed
  from 15 to 5 after the pilot (test frames) showed too few detected boxes at step 15. This is
  recorded in `configs/default.yaml`. It changes how many frames are sampled, not the model,
  the thresholds or the rule, and step 5 was chosen for sample size, not for which classes
  pass. Not fixed (cannot be undone); disclosed.

## 3. Colour channel order

- **Images are BGR throughout [run].** OpenCV reads BGR; the per-channel attenuation is mapped
  by name to BGR indices (k = blue 0.6, green 0.7, red 1.0).
- **The detector is fed BGR arrays correctly [run].** Ultralytics treats NumPy input as BGR
  (`ultralytics/data/loaders.py`). On a test frame, predicting from a BGR array gives exactly
  the boxes predicted from the image file; an RGB array would give 0 of 1 detections.
- **Drawing converts BGR to RGB once**, in the app and gallery, before `murk.draw.render`.
- Unit tests check sRGB/linear round trips and that red is attenuated most
  (`tests/test_degrade.py`).

## 4. Coordinates

- **Label coordinates are 960x540, frames are extracted at 960x540 [run].** All 14,674 frames
  are 960x540, so boxes need no rescaling.
- **YOLO conversion round-trips [run].** All 35,565 YOLO label boxes convert back to the clipped
  CSV boxes within 0.0007 px, with the same count and class in every frame.
  - *Finding in the check itself, fixed:* the first version paired boxes by sorting their
    coordinates and reported a 258 px difference in 231 frames. Boxes at x = 0 are stored as
    -0.0002 after rounding, which changed the sort order. Pairing each box with its nearest
    label box of the same class gives 0.0006 px. The labels were never wrong.
- **742 boxes extend past the image edge** and are clipped to it (Phase 3, `data_report.md`).
- **Detections are in original-image pixels.** Ultralytics scales boxes back from the 640 px
  network input (`scale_boxes` in its predictor), so they are compared with labels directly.

## 5. IoU and matching

- **IoU equals torchvision's `box_iou` [run]** on 40,000 random box pairs (difference 0).
- **Matching** is greedy one-to-one by IoU, highest first, same class required, confidence
  >= 0.25 (`murk.detect.match_objects`, tests in `tests/test_detect.py`). Greedy matching can
  differ from optimal assignment when boxes overlap heavily; not measured.
- **Finding, fixed (Phase 6):** the loss-reason labels checked "another class overlaps" before
  "a same-class box just misses IoU 0.5", so 13 near misses (fish 12, small_fish 1) were called
  wrong-class. The order was corrected and both IoUs are now stored for every loss.

## 6. Frame numbers

- **Off-by-one checked three ways.**
  - Phase 3: every video's frame count equals its number of label files (89/89).
  - Phase 3: the labelled area differs most from the background at offset 0, compared with
    offsets -3 to +3 (`outputs/alignment_check.txt`).
  - **[run]** every labelled frame (12,444) has an extracted image, and frame numbering starts
    at 1 in every video, as in the labels.
- **Large fish showed no clear one-frame lag** in a three-fish neighbour-frame check (Phase 3);
  this covered only three fish.

## 7. Search and statistics

- **Bisection assumes an object stays lost once lost.** Against an exhaustive grid on the pilot
  frames it agreed on 99.7% of outcomes and 95.2% of breaking points within 0.10, but it can
  overstate breaking points for objects that flicker and undercounts those cases (stated in
  the limitations).
- **Finding, fixed (Phase 5):** the first summary took medians over objects that broke only,
  which dropped objects lost with no murk and made blur look like it helped at sigma 8. Medians
  now include every object (lost at zero = 0, never lost = above 3).
- **Bootstrap over whole videos**, since frames within a video are not independent. With 3-4
  videos there are only 10-35 distinct resamples, so the intervals are unreliable; per-video
  values are shown beside them.

## 8. Reproducibility

- **Results regenerate from the scripts [run, 2026-12-09].** The pilot and the main
  breaking-point run were rerun into fresh folders (`--frames-from`, `--out`) and compared row
  by row, all columns, with `scripts/19_compare_runs.py`: pilot 375/375 breaking-point rows and
  157/157 clean-object rows identical; main run 2,685/2,685 and 1,142/1,142 identical (24 min on
  the RTX 5060 laptop GPU). Rerunning the report, analysis, gallery, loss-reason and contrast
  scripts left every file in `results/` byte-identical.
- **GPU batching matters.** Predicting the same images one at a time instead of in the
  scripts' batches flips 15 of 1,804 results at the threshold (Phase 6); the batched rerun
  reproduces all 15. Exact reproduction needs the same batching; other GPUs or drivers may
  differ slightly.
- **Seeds are fixed** for splitting, sampling, training and bootstrap (`configs/default.yaml`).

## 9. Other

- **Water colour uses the labels.** `B` is the median colour outside the labelled boxes. That
  is legitimate (labels are known for every searched frame), but the demo cannot do it for
  uploaded images and uses the whole image instead.
- **Eye-check images stay out of `results/`.** A first start of the full run wrote eye-check
  images into `results/check_pairs/`; it was stopped before any image was written and the
  path moved to `outputs/`. An empty `results/check_pairs/` folder remains (git ignores empty
  folders).
