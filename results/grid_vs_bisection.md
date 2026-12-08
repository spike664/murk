# Phase 5.2: bisection vs exhaustive grid (pilot frames)

- Frames: 50; blur levels [0.0, 2.0, 4.0, 6.0, 8.0]; grid step 0.05 (61 s values); bisection: coarse step 0.25, tolerance 0.05
- Criterion fixed before running (config `search.agreement`): outcome agreement >= 95% and >= 95% of both-break pairs within 0.1 in s.
- **Result: AGREES well enough**

## Detector calls (distinct degraded images, incl. the clean frame)

- Bisection: 2870; grid: 10082; bisection uses 28.5% of the grid's calls (71.5% saved)
- Wall time for both together: 564 s (11810 distinct images)

## Agreement

### All pairs

- (object, blur) pairs: 375
- same outcome: 374 (99.7%)
- both break: 252; |difference| <= 0.1: 240 (95.2%)
- |s_break(bisection) - s_break(grid)|: median 0.019, 95th percentile 0.087, max 2.263
- outcome pairs (bisection -> grid): break -> break: 252, lost_at_zero -> lost_at_zero: 93, survives_max -> break: 1, survives_max -> survives_max: 29

### Non-monotonic pairs (flagged by bisection 27, by grid 47; either: 47)

- (object, blur) pairs: 47
- same outcome: 46 (97.9%)
- both break: 28; |difference| <= 0.1: 18 (64.3%)
- |s_break(bisection) - s_break(grid)|: median 0.072, 95th percentile 0.431, max 2.263
- outcome pairs (bisection -> grid): break -> break: 28, lost_at_zero -> lost_at_zero: 18, survives_max -> break: 1

### Monotonic pairs (neither flags non-monotonic)

- (object, blur) pairs: 328
- same outcome: 328 (100.0%)
- both break: 224; |difference| <= 0.1: 222 (99.1%)
- |s_break(bisection) - s_break(grid)|: median 0.019, 95th percentile 0.044, max 0.119
- outcome pairs (bisection -> grid): break -> break: 224, lost_at_zero -> lost_at_zero: 75, survives_max -> survives_max: 29

## Other

- Outcome disagreements by class: {'small_fish': 1}
- Reproducibility: rerun bisection equals the stored pilot CSV for 375 of 375 pairs (stored pilot: 375 pairs).
