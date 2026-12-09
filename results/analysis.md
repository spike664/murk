# Phase 6: breaking-point analysis (test split, main run)

Loss s = the murk strength (simulator units) at which an object is no longer detected by the hit rule. lost_at_zero counts as 0; survives_max as above 3. Medians are over all objects, not over 'break' outcomes only. Blur sigma is in px at the original 1920x1080 size. Only objects found in the clean frame are searched (see `results/summary.md` for exclusions). Pooled results are dominated by small_fish (284 of 537 searched boxes).

## Reporting rule

Classes reported: fish, crab, starfish. Counts only (too few to conclude):

- small_fish: 284 boxes found clean, 34 animals, 2 videos - too few to conclude.
- shrimp: 3 boxes found clean, 1 animals, 1 videos - too few to conclude.
- jellyfish: 9 boxes found clean, 2 animals, 2 videos - too few to conclude.

## Per class

Intervals: 95% percentile bootstrap over videos (whole videos resampled, 2000 draws, seed 0). With 3-4 videos they are unreliable; each video's own median (and its number of boxes) is listed next to them.

### fish: 75 boxes, 3 animals, 3 videos

**Only 3 videos:** the 95% interval resamples whole videos and can take only 10 different resamples, so it is unreliable; read it together with each video's own median.

| sigma | median loss s | 95% interval (videos) | each video's median (boxes) | lost at s=0 | still found at s=3 | still detected at s=1 |
|---:|---:|---|---|---:|---:|---:|
| 0 | 1.19 | 0.47 - 1.81 | 02-20 19:18: 0.47 (8); 02-22 22:22: 1.81 (15); 03-06 22:03: 1.19 (52) | 0% | 3% | 59% |
| 2 | 1.19 | 0.44 - 2.00 | 02-20 19:18: 0.44 (8); 02-22 22:22: 2.00 (15); 03-06 22:03: 1.19 (52) | 3% | 3% | 57% |
| 4 | 1.12 | 0.31 - 2.00 | 02-20 19:18: 0.31 (8); 02-22 22:22: 2.00 (15); 03-06 22:03: 1.12 (52) | 5% | 4% | 57% |
| 6 | 1.03 | 0.06 - 2.38 | 02-20 19:18: 0.06 (8); 02-22 22:22: 2.38 (15); 03-06 22:03: 1.03 (52) | 11% | 5% | 51% |
| 8 | 0.97 | 0.00 - 2.59 | 02-20 19:18: 0.00 (8); 02-22 22:22: 2.59 (15); 03-06 22:03: 0.88 (52) | 21% | 5% | 44% |

### crab: 77 boxes, 6 animals, 4 videos

**Only 4 videos:** the 95% interval resamples whole videos and can take only 35 different resamples, so it is unreliable; read it together with each video's own median.

| sigma | median loss s | 95% interval (videos) | each video's median (boxes) | lost at s=0 | still found at s=3 | still detected at s=1 |
|---:|---:|---|---|---:|---:|---:|
| 0 | 1.09 | 0.88 - 1.19 | 02-22 22:22: 0.84 (7); 03-19 11:42: 0.97 (27); 03-19 19:56: >3 (2); 03-21 04:10: 1.19 (41) | 0% | 3% | 56% |
| 2 | 1.00 | 0.84 - 1.16 | 02-22 22:22: 1.09 (7); 03-19 11:42: 0.84 (27); 03-19 19:56: >3 (2); 03-21 04:10: 1.03 (41) | 1% | 3% | 45% |
| 4 | 0.69 | 0.56 - 0.81 | 02-22 22:22: 0.81 (7); 03-19 11:42: 0.56 (27); 03-19 19:56: 2.94 (2); 03-21 04:10: 0.72 (41) | 5% | 1% | 3% |
| 6 | 0.22 | 0.00 - 0.25 | 02-22 22:22: 0.00 (7); 03-19 11:42: 0.16 (27); 03-19 19:56: 2.75 (2); 03-21 04:10: 0.25 (41) | 29% | 1% | 3% |
| 8 | 0.00 | 0.00 - 0.00 | 02-22 22:22: 0.00 (7); 03-19 11:42: 0.00 (27); 03-19 19:56: 2.53 (2); 03-21 04:10: 0.00 (41) | 95% | 1% | 3% |

### starfish: 89 boxes, 4 animals, 4 videos

**Only 4 videos:** the 95% interval resamples whole videos and can take only 35 different resamples, so it is unreliable; read it together with each video's own median.

| sigma | median loss s | 95% interval (videos) | each video's median (boxes) | lost at s=0 | still found at s=3 | still detected at s=1 |
|---:|---:|---|---|---:|---:|---:|
| 0 | 1.56 | 0.03 - 1.59 | 02-21 06:50: 1.56 (48); 02-22 22:22: 1.59 (33); 03-19 17:07: 0.78 (3); 03-20 10:50: 0.03 (5) | 0% | 0% | 89% |
| 2 | 1.47 | 0.00 - 1.47 | 02-21 06:50: 1.41 (48); 02-22 22:22: 1.47 (33); 03-19 17:07: 0.81 (3); 03-20 10:50: 0.00 (5) | 6% | 0% | 88% |
| 4 | 1.12 | 0.00 - 1.34 | 02-21 06:50: 1.03 (48); 02-22 22:22: 1.34 (33); 03-19 17:07: 0.62 (3); 03-20 10:50: 0.00 (5) | 6% | 0% | 73% |
| 6 | 0.62 | 0.00 - 1.16 | 02-21 06:50: 0.53 (48); 02-22 22:22: 1.16 (33); 03-19 17:07: 0.00 (3); 03-20 10:50: 0.00 (5) | 8% | 0% | 37% |
| 8 | 0.00 | 0.00 - 0.91 | 02-21 06:50: 0.00 (48); 02-22 22:22: 0.91 (33); 03-19 17:07: 0.00 (3); 03-20 10:50: 0.00 (5) | 60% | 0% | 10% |

### all classes pooled: 537 boxes, 50 animals, 11 videos (dominated by small_fish: 284 of 537 boxes)

| sigma | median loss s | 95% interval (videos) | each video's median (boxes) | lost at s=0 | still found at s=3 | still detected at s=1 |
|---:|---:|---|---|---:|---:|---:|
| 0 | 1.50 | 1.03 - 1.62 | 02-20 19:18: 0.47 (8); 02-21 06:50: 1.56 (58); 02-22 22:22: 1.59 (55); 03-06 22:03: 1.19 (52); 03-06 22:24: 0.22 (3); 03-19 11:42: 0.97 (27); 03-19 17:07: 1.84 (277); 03-19 19:56: >3 (2); 03-20 10:50: 0.59 (12); 03-21 00:58: 0.25 (2); 03-21 04:10: 1.19 (41) | 0% | 13% | 70% |
| 2 | 1.34 | 0.97 - 1.47 | 02-20 19:18: 0.44 (8); 02-21 06:50: 1.41 (58); 02-22 22:22: 1.47 (55); 03-06 22:03: 1.19 (52); 03-06 22:24: 0.00 (3); 03-19 11:42: 0.84 (27); 03-19 17:07: 1.69 (277); 03-19 19:56: >3 (2); 03-20 10:50: 0.75 (12); 03-21 00:58: 0.00 (2); 03-21 04:10: 1.03 (41) | 4% | 13% | 65% |
| 4 | 0.88 | 0.66 - 1.16 | 02-20 19:18: 0.31 (8); 02-21 06:50: 1.03 (58); 02-22 22:22: 1.34 (55); 03-06 22:03: 1.12 (52); 03-06 22:24: 0.00 (3); 03-19 11:42: 0.56 (27); 03-19 17:07: 0.84 (277); 03-19 19:56: 2.94 (2); 03-20 10:50: 0.59 (12); 03-21 00:58: 0.00 (2); 03-21 04:10: 0.72 (41) | 15% | 8% | 46% |
| 6 | 0.31 | 0.00 - 1.00 | 02-20 19:18: 0.06 (8); 02-21 06:50: 0.53 (58); 02-22 22:22: 1.16 (55); 03-06 22:03: 1.03 (52); 03-06 22:24: 0.00 (3); 03-19 11:42: 0.16 (27); 03-19 17:07: 0.00 (277); 03-19 19:56: 2.75 (2); 03-20 10:50: 0.56 (12); 03-21 00:58: 0.00 (2); 03-21 04:10: 0.25 (41) | 37% | 2% | 25% |
| 8 | 0.00 | 0.00 - 0.84 | 02-20 19:18: 0.00 (8); 02-21 06:50: 0.00 (58); 02-22 22:22: 0.91 (55); 03-06 22:03: 0.88 (52); 03-06 22:24: 0.00 (3); 03-19 11:42: 0.00 (27); 03-19 17:07: 0.00 (277); 03-19 19:56: 2.53 (2); 03-20 10:50: 0.44 (12); 03-21 00:58: 0.00 (2); 03-21 04:10: 0.00 (41) | 72% | 1% | 12% |

## Do the videos agree?

Pooled medians, sigma 0 -> sigma 8: fish 1.19 -> 0.97; crab 1.09 -> 0.00; starfish 1.56 -> 0.00. Taken alone, these would say that fish lose least to blur and that starfish withstand the most murk without blur. **The videos disagree, so neither statement holds as a general one:** each pooled median is driven mostly by the video with the most boxes. Range over videos (sigma 0 median; change from sigma 0 to sigma 8):

- fish (3 videos): sigma 0 median 0.47 to 1.81; change -0.47 to +0.78
- crab (4 videos): sigma 0 median 0.84 to >3; change -1.19 to -0.84 (1 video(s) with survivors excluded)
- starfish (4 videos): sigma 0 median 0.03 to 1.59; change -1.56 to -0.03

| class | video | boxes | animals | median loss s, sigma 0 | sigma 8 | change |
|---|---|---:|---:|---:|---:|---:|
| fish | 03-06 22:03 | 52 | 1 | 1.19 | 0.88 | -0.31 |
| fish | 02-22 22:22 | 15 | 1 | 1.81 | 2.59 | +0.78 |
| fish | 02-20 19:18 | 8 | 1 | 0.47 | 0.00 | -0.47 |
| crab | 03-21 04:10 | 41 | 2 | 1.19 | 0.00 | -1.19 |
| crab | 03-19 11:42 | 27 | 2 | 0.97 | 0.00 | -0.97 |
| crab | 02-22 22:22 | 7 | 1 | 0.84 | 0.00 | -0.84 |
| crab | 03-19 19:56 | 2 | 1 | >3 | 2.53 | - |
| starfish | 02-21 06:50 | 48 | 1 | 1.56 | 0.00 | -1.56 |
| starfish | 02-22 22:22 | 33 | 1 | 1.59 | 0.91 | -0.69 |
| starfish | 03-20 10:50 | 5 | 1 | 0.03 | 0.00 | -0.03 |
| starfish | 03-19 17:07 | 3 | 1 | 0.78 | 0.00 | -0.78 |

Read class comparisons in this report as statements about these pooled medians and these few videos, not about fish, crab or starfish in general.

## Is the blur difference between fish and the other classes box size?

The question only applies to the pooled medians above; fish videos themselves disagree about how much blur matters.

- Fish boxes are large: 91% are in the largest size third. Crab (95%) and starfish (97%) are almost all in the smallest third. Class and size therefore overlap very little.
- The few objects outside their class's usual size are too few (and from too few animals and videos) to separate the two; see the table. They also point in different directions (e.g. large crab boxes vs large small_fish boxes at sigma 8).
- Fish also differ from crab and starfish in other ways (shape, movement, contrast, which videos they appear in). **The data cannot say whether the smaller pooled blur effect on fish (not seen in every fish video) comes from box size, from the class, or from anything else that differs between these few animals and videos.** Blur in px affects small objects more by construction, so size is a plausible candidate, not a shown cause.
- 'Lost' does not mean the same thing for each class (`results/loss_reasons.md`, at s_break, all blur levels): fish: 33% no detection nearby, 42% wrong class, 25% box off target; crab: 100% no detection nearby, 0% wrong class, 0% box off target; starfish: 97% no detection nearby, 2% wrong class, 0% box off target. Fish mostly stay detected but get another class or a box that drifts off; crab and starfish detections disappear. So the fish-vs-others blur comparison also compares different kinds of failure.

### By class and size third (* = counts-only class)

Size thirds over all 537 searched boxes: smallest <= 3315 px^2, middle <= 6925 px^2, largest above (areas at 960x540).

| class | size third | boxes | animals | videos | median loss s sigma 0 | sigma 4 | sigma 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| fish | middle third | 7 | 2 | 2 | 0.31 | 0.12 | 0.00 |
| fish | largest third | 68 | 3 | 3 | 1.28 | 1.25 | 1.00 |
| crab | smallest third | 73 | 4 | 3 | 1.09 | 0.66 | 0.00 |
| crab | largest third | 4 | 2 | 2 | 1.00 | 0.97 | 1.00 |
| starfish | smallest third | 86 | 3 | 3 | 1.56 | 1.12 | 0.00 |
| starfish | middle third | 3 | 1 | 1 | 0.78 | 0.62 | 0.00 |
| small_fish * | smallest third | 37 | 19 | 2 | 1.47 | 0.31 | 0.00 |
| small_fish * | middle third | 140 | 28 | 2 | 1.62 | 0.72 | 0.00 |
| small_fish * | largest third | 107 | 17 | 1 | 2.62 | 1.97 | 0.00 |
| shrimp * | middle third | 3 | 1 | 1 | 0.22 | 0.00 | 0.00 |
| jellyfish * | smallest third | 7 | 1 | 1 | 1.69 | 1.50 | 1.09 |
| jellyfish * | middle third | 2 | 1 | 1 | 0.25 | 0.00 | 0.00 |

## Figures (results/figures)

- `failure_map.png`: share of clean-detected objects still detected over murk s (x) and blur sigma (y), one row per reported class and one pooled.
- `share_detected.png`: the same shares as curves, one line per blur level.
- `median_loss.png`: median loss s per blur level with 95% video-bootstrap intervals and each video's median.
- `size_vs_class.png`: box size by class, and loss s against box size at sigma 0 and 8.
- `size_thirds.png`: median loss s by box-size third (pooled, dominated by small_fish).
- `gallery.png` (scripts/16_gallery.py): last detected vs first missed, typical and unusual cases; carries the dataset credit and licence (CC BY-SA 4.0).
- `contrast_check.png` (scripts/18_contrast_check.py): rough real-water check.

Limitations: see `results/data_report.md` (reporting rule and limitations).
