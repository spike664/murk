# Breaking-point run summary

Medians count lost_at_zero as s = 0 and survives_max as above s_max (3); they are not taken over break outcomes only.

- Frames in this run: 374 (of 374 sampled test frames with labelled objects; 448 sampled in total, every 5th frame per video)
- Videos: 12
- Labelled objects: 1142; found clean: 556

## Clean detection and exclusions by class

| class | labelled | found clean (searched) | excluded | distinct tracks found | videos found |
|---|---:|---:|---:|---:|---:|
| fish | 86 | 76 | 10 | 3 | 3 |
| small_fish | 383 | 296 | 87 | 35 | 2 |
| crab | 392 | 79 | 313 | 6 | 4 |
| shrimp | 17 | 3 | 14 | 1 | 1 |
| jellyfish | 24 | 10 | 14 | 2 | 2 |
| starfish | 240 | 92 | 148 | 4 | 4 |

## Reporting rule

Rule: report a class only if >= 30 objects are found clean, from >= 3 videos.

| class | found objects (boxes) | distinct tracks | videos | breaking points |
|---|---:|---:|---:|---|
| fish | 76 | 3 | 3 | reported |
| small_fish | 296 | 35 | 2 | too few to conclude (counts only) |
| crab | 79 | 6 | 4 | reported |
| shrimp | 3 | 1 | 1 | too few to conclude (counts only) |
| jellyfish | 10 | 2 | 2 | too few to conclude (counts only) |
| starfish | 92 | 4 | 4 | reported |

## Outcomes by blur level (all classes)

| sigma (px, original size) | objects | break | lost_at_zero | survives_max | non-monotonic | median loss s (all objects) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 556 | 477 | 0 | 79 | 19 | 1.56 |
| 2 | 556 | 449 | 27 | 80 | 26 | 1.42 |
| 4 | 556 | 432 | 74 | 50 | 42 | 0.97 |
| 6 | 556 | 350 | 190 | 16 | 46 | 0.38 |
| 8 | 556 | 156 | 390 | 10 | 30 | 0.00 |

## Outcomes by class (all blur levels)

| class | animals (tracks) | videos | rows | break | lost_at_zero | survives_max | median loss s, sigma 0 (all objects) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fish | 3 | 3 | 380 | 329 | 32 | 19 | 1.23 |
| small_fish | 35 | 2 | 1480 | 824 | 448 | 208 | 2.03 |
| crab | 6 | 4 | 395 | 282 | 105 | 8 | 1.09 |
| shrimp | 1 | 1 | 15 | 4 | 11 | 0 | 0.22 |
| jellyfish | 2 | 2 | 50 | 42 | 8 | 0 | 1.70 |
| starfish | 4 | 4 | 460 | 383 | 77 | 0 | 1.59 |

## Cost (frames run in this invocation)

- Detector calls (distinct degraded images): 22018 (58.9 per frame; 39.6 per searched object)
- Time: 1175 s total, 3.14 s per frame (median 3.72, max 9.21)
- Time per detector call: 53 ms (degradation + prediction + matching)
