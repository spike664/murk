# Breaking-point run summary

Medians count lost_at_zero as s = 0 and survives_max as above s_max (3); they are not taken over break outcomes only.

- Frames in this run: 374 (of 374 sampled test frames with labelled objects; 448 sampled in total, every 5th frame per video)
- Videos: 12
- Labelled objects: 1142; found clean: 508

## Clean detection and exclusions by class

| class | labelled | found clean (searched) | excluded | distinct tracks found | videos found |
|---|---:|---:|---:|---:|---:|
| fish | 86 | 74 | 12 | 3 | 3 |
| small_fish | 383 | 259 | 124 | 34 | 2 |
| crab | 392 | 76 | 316 | 6 | 4 |
| shrimp | 17 | 3 | 14 | 1 | 1 |
| jellyfish | 24 | 9 | 15 | 2 | 2 |
| starfish | 240 | 87 | 153 | 4 | 4 |

## Reporting rule

Rule: report a class only if >= 30 objects are found clean, from >= 3 videos.

| class | found objects (boxes) | distinct tracks | videos | breaking points |
|---|---:|---:|---:|---|
| fish | 74 | 3 | 3 | reported |
| small_fish | 259 | 34 | 2 | too few to conclude (counts only) |
| crab | 76 | 6 | 4 | reported |
| shrimp | 3 | 1 | 1 | too few to conclude (counts only) |
| jellyfish | 9 | 2 | 2 | too few to conclude (counts only) |
| starfish | 87 | 4 | 4 | reported |

## Outcomes by blur level (all classes)

| sigma (px, original size) | objects | break | lost_at_zero | survives_max | non-monotonic | median loss s (all objects) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 508 | 457 | 0 | 51 | 8 | 1.41 |
| 2 | 508 | 439 | 19 | 50 | 16 | 1.22 |
| 4 | 508 | 402 | 80 | 26 | 26 | 0.80 |
| 6 | 508 | 297 | 206 | 5 | 38 | 0.20 |
| 8 | 508 | 136 | 369 | 3 | 21 | 0.00 |

## Outcomes by class (all blur levels)

| class | animals (tracks) | videos | rows | break | lost_at_zero | survives_max | median loss s, sigma 0 (all objects) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fish | 3 | 3 | 370 | 335 | 28 | 7 | 1.17 |
| small_fish | 34 | 2 | 1295 | 710 | 461 | 124 | 1.62 |
| crab | 6 | 4 | 380 | 272 | 104 | 4 | 1.06 |
| shrimp | 1 | 1 | 15 | 4 | 11 | 0 | 0.12 |
| jellyfish | 2 | 2 | 45 | 40 | 5 | 0 | 1.62 |
| starfish | 4 | 4 | 435 | 370 | 65 | 0 | 1.53 |

## Cost (frames run in this invocation)

- Detector calls (distinct degraded images): 21303 (57.0 per frame; 41.9 per searched object)
- Time: 1100 s total, 2.94 s per frame (median 3.66, max 7.63)
- Time per detector call: 52 ms (degradation + prediction + matching)
