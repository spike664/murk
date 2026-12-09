# Breaking-point run summary

Medians count lost_at_zero as s = 0 and survives_max as above s_max (3); they are not taken over break outcomes only.

- Frames in this run: 374 (of 374 sampled test frames with labelled objects; 448 sampled in total, every 5th frame per video)
- Videos: 12
- Labelled objects: 1142; found clean: 537

## Clean detection and exclusions by class

| class | labelled | found clean (searched) | excluded | distinct tracks found | videos found |
|---|---:|---:|---:|---:|---:|
| fish | 86 | 75 | 11 | 3 | 3 |
| small_fish | 383 | 284 | 99 | 34 | 2 |
| crab | 392 | 77 | 315 | 6 | 4 |
| shrimp | 17 | 3 | 14 | 1 | 1 |
| jellyfish | 24 | 9 | 15 | 2 | 2 |
| starfish | 240 | 89 | 151 | 4 | 4 |

## Reporting rule

Rule: report a class only if >= 30 objects are found clean, from >= 3 videos.

| class | found objects (boxes) | distinct tracks | videos | breaking points |
|---|---:|---:|---:|---|
| fish | 75 | 3 | 3 | reported |
| small_fish | 284 | 34 | 2 | too few to conclude (counts only) |
| crab | 77 | 6 | 4 | reported |
| shrimp | 3 | 1 | 1 | too few to conclude (counts only) |
| jellyfish | 9 | 2 | 2 | too few to conclude (counts only) |
| starfish | 89 | 4 | 4 | reported |

## Outcomes by blur level (all classes)

| sigma (px, original size) | objects | break | lost_at_zero | survives_max | non-monotonic | median loss s (all objects) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 537 | 497 | 0 | 40 | 18 | 1.69 |
| 2 | 537 | 468 | 21 | 48 | 17 | 1.59 |
| 4 | 537 | 420 | 81 | 36 | 37 | 1.31 |
| 6 | 537 | 325 | 198 | 14 | 68 | 0.34 |
| 8 | 537 | 142 | 385 | 10 | 53 | 0.00 |

## Outcomes by class (all blur levels)

| class | animals (tracks) | videos | rows | break | lost_at_zero | survives_max | median loss s, sigma 0 (all objects) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fish | 3 | 3 | 375 | 322 | 30 | 23 | 1.12 |
| small_fish | 34 | 2 | 1420 | 826 | 469 | 125 | 1.75 |
| crab | 6 | 4 | 385 | 285 | 100 | 0 | 1.00 |
| shrimp | 1 | 1 | 15 | 4 | 11 | 0 | 0.28 |
| jellyfish | 2 | 2 | 45 | 40 | 5 | 0 | 1.50 |
| starfish | 4 | 4 | 445 | 375 | 70 | 0 | 2.19 |

## Cost (frames run in this invocation)

- Detector calls (distinct degraded images): 21754 (58.2 per frame; 40.5 per searched object)
- Time: 1124 s total, 3.01 s per frame (median 3.68, max 8.96)
- Time per detector call: 52 ms (degradation + prediction + matching)
