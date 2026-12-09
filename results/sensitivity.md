# Phase 5.4: sensitivity of breaking points

Each setting reruns the main search on the same 374 frames with one thing changed. Loss s = murk strength at which an object is lost (lost_at_zero = 0, survives_max = above 3); medians over all objects. 'About the same' = within 0.1 in s (search precision, 5.2). Classes shown: those meeting the reporting rule in the main run (fish, crab, starfish); the pooled row is dominated by small_fish (most objects).

## conf015: {'conf': 0.15}

### A. Clean detection (boxes / animals / videos) and reporting rule

| class | main | this setting | rule met (main -> setting) |
|---|---|---|---|
| fish | 75 / 3 / 3 | 76 / 3 / 3 | yes -> yes |
| small_fish | 284 / 34 / 2 | 296 / 35 / 2 | no -> no |
| crab | 77 / 6 / 4 | 79 / 6 / 4 | yes -> yes |
| shrimp | 3 / 1 / 1 | 3 / 1 / 1 | no -> no |
| jellyfish | 9 / 2 / 2 | 10 / 2 / 2 | no -> no |
| starfish | 89 / 4 / 4 | 92 / 4 / 4 | yes -> yes |

Objects found clean in both runs: 537 (main 537, this setting 556).

### B. All objects each run finds clean: median loss s

| group | sigma | main: n, median | setting: n, median |
|---|---:|---|---|
| fish | 0 | 75, 1.19 | 76, 1.23 |
| fish | 2 | 75, 1.19 | 76, 1.19 |
| fish | 4 | 75, 1.12 | 76, 1.14 |
| fish | 6 | 75, 1.03 | 76, 1.05 |
| fish | 8 | 75, 0.97 | 76, 0.95 |
| crab | 0 | 77, 1.09 | 79, 1.09 |
| crab | 2 | 77, 1.00 | 79, 1.03 |
| crab | 4 | 77, 0.69 | 79, 0.72 |
| crab | 6 | 77, 0.22 | 79, 0.25 |
| crab | 8 | 77, 0.00 | 79, 0.00 |
| starfish | 0 | 89, 1.56 | 92, 1.59 |
| starfish | 2 | 89, 1.47 | 92, 1.50 |
| starfish | 4 | 89, 1.12 | 92, 1.16 |
| starfish | 6 | 89, 0.62 | 92, 0.66 |
| starfish | 8 | 89, 0.00 | 92, 0.00 |
| all classes (pooled; dominated by small_fish) | 0 | 537, 1.50 | 556, 1.56 |
| all classes (pooled; dominated by small_fish) | 2 | 537, 1.34 | 556, 1.42 |
| all classes (pooled; dominated by small_fish) | 4 | 537, 0.88 | 556, 0.97 |
| all classes (pooled; dominated by small_fish) | 6 | 537, 0.31 | 556, 0.38 |
| all classes (pooled; dominated by small_fish) | 8 | 537, 0.00 | 556, 0.00 |

### C. Objects found clean in both runs

| group | animals | videos | sigma | n | median main | median setting | lost earlier / same / later | Spearman |
|---|---:|---:|---:|---:|---|---|---|---:|
| fish | 3 | 3 | 0 | 75 | 1.19 | 1.25 | 0 / 68 / 7 | 1.00 |
| fish | 3 | 3 | 2 | 75 | 1.19 | 1.19 | 0 / 66 / 9 | 1.00 |
| fish | 3 | 3 | 4 | 75 | 1.12 | 1.16 | 0 / 68 / 7 | 1.00 |
| fish | 3 | 3 | 6 | 75 | 1.03 | 1.06 | 0 / 68 / 7 | 1.00 |
| fish | 3 | 3 | 8 | 75 | 0.97 | 0.97 | 0 / 67 / 8 | 1.00 |
| crab | 6 | 4 | 0 | 77 | 1.09 | 1.12 | 0 / 71 / 6 | 0.99 |
| crab | 6 | 4 | 2 | 77 | 1.00 | 1.03 | 0 / 74 / 3 | 0.96 |
| crab | 6 | 4 | 4 | 77 | 0.69 | 0.72 | 0 / 72 / 5 | 0.99 |
| crab | 6 | 4 | 6 | 77 | 0.22 | 0.28 | 0 / 72 / 5 | 0.98 |
| crab | 6 | 4 | 8 | 77 | 0.00 | 0.00 | 0 / 75 / 2 | 1.00 |
| starfish | 4 | 4 | 0 | 89 | 1.56 | 1.59 | 0 / 88 / 1 | 0.97 |
| starfish | 4 | 4 | 2 | 89 | 1.47 | 1.50 | 0 / 89 / 0 | 0.97 |
| starfish | 4 | 4 | 4 | 89 | 1.12 | 1.16 | 0 / 89 / 0 | 0.99 |
| starfish | 4 | 4 | 6 | 89 | 0.62 | 0.66 | 0 / 88 / 1 | 0.99 |
| starfish | 4 | 4 | 8 | 89 | 0.00 | 0.00 | 0 / 88 / 1 | 0.99 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 0 | 537 | 1.50 | 1.59 | 0 / 381 / 156 | 0.96 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 2 | 537 | 1.34 | 1.44 | 0 / 384 / 153 | 0.97 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 4 | 537 | 0.88 | 1.03 | 0 / 401 / 136 | 0.95 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 6 | 537 | 0.31 | 0.38 | 0 / 431 / 106 | 0.94 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 8 | 537 | 0.00 | 0.00 | 0 / 494 / 43 | 0.96 |

## conf040: {'conf': 0.4}

### A. Clean detection (boxes / animals / videos) and reporting rule

| class | main | this setting | rule met (main -> setting) |
|---|---|---|---|
| fish | 75 / 3 / 3 | 74 / 3 / 3 | yes -> yes |
| small_fish | 284 / 34 / 2 | 259 / 34 / 2 | no -> no |
| crab | 77 / 6 / 4 | 76 / 6 / 4 | yes -> yes |
| shrimp | 3 / 1 / 1 | 3 / 1 / 1 | no -> no |
| jellyfish | 9 / 2 / 2 | 9 / 2 / 2 | no -> no |
| starfish | 89 / 4 / 4 | 87 / 4 / 4 | yes -> yes |

Objects found clean in both runs: 508 (main 537, this setting 508).

### B. All objects each run finds clean: median loss s

| group | sigma | main: n, median | setting: n, median |
|---|---:|---|---|
| fish | 0 | 75, 1.19 | 74, 1.17 |
| fish | 2 | 75, 1.19 | 74, 1.09 |
| fish | 4 | 75, 1.12 | 74, 1.11 |
| fish | 6 | 75, 1.03 | 74, 0.98 |
| fish | 8 | 75, 0.97 | 74, 0.92 |
| crab | 0 | 77, 1.09 | 76, 1.06 |
| crab | 2 | 77, 1.00 | 76, 0.97 |
| crab | 4 | 77, 0.69 | 76, 0.64 |
| crab | 6 | 77, 0.22 | 76, 0.12 |
| crab | 8 | 77, 0.00 | 76, 0.00 |
| starfish | 0 | 89, 1.56 | 87, 1.53 |
| starfish | 2 | 89, 1.47 | 87, 1.41 |
| starfish | 4 | 89, 1.12 | 87, 1.06 |
| starfish | 6 | 89, 0.62 | 87, 0.56 |
| starfish | 8 | 89, 0.00 | 87, 0.00 |
| all classes (pooled; dominated by small_fish) | 0 | 537, 1.50 | 508, 1.41 |
| all classes (pooled; dominated by small_fish) | 2 | 537, 1.34 | 508, 1.22 |
| all classes (pooled; dominated by small_fish) | 4 | 537, 0.88 | 508, 0.80 |
| all classes (pooled; dominated by small_fish) | 6 | 537, 0.31 | 508, 0.20 |
| all classes (pooled; dominated by small_fish) | 8 | 537, 0.00 | 508, 0.00 |

### C. Objects found clean in both runs

| group | animals | videos | sigma | n | median main | median setting | lost earlier / same / later | Spearman |
|---|---:|---:|---:|---:|---|---|---|---:|
| fish | 3 | 3 | 0 | 74 | 1.19 | 1.17 | 13 / 61 / 0 | 0.99 |
| fish | 3 | 3 | 2 | 74 | 1.19 | 1.09 | 18 / 56 / 0 | 0.99 |
| fish | 3 | 3 | 4 | 74 | 1.14 | 1.11 | 19 / 55 / 0 | 0.99 |
| fish | 3 | 3 | 6 | 74 | 1.03 | 0.98 | 16 / 58 / 0 | 1.00 |
| fish | 3 | 3 | 8 | 74 | 0.98 | 0.92 | 14 / 60 / 0 | 0.98 |
| crab | 6 | 4 | 0 | 76 | 1.09 | 1.06 | 6 / 70 / 0 | 0.98 |
| crab | 6 | 4 | 2 | 76 | 1.00 | 0.97 | 5 / 71 / 0 | 0.97 |
| crab | 6 | 4 | 4 | 76 | 0.67 | 0.64 | 3 / 73 / 0 | 0.99 |
| crab | 6 | 4 | 6 | 76 | 0.22 | 0.12 | 6 / 70 / 0 | 0.97 |
| crab | 6 | 4 | 8 | 76 | 0.00 | 0.00 | 3 / 73 / 0 | 0.86 |
| starfish | 4 | 4 | 0 | 87 | 1.56 | 1.53 | 3 / 84 / 0 | 0.94 |
| starfish | 4 | 4 | 2 | 87 | 1.47 | 1.41 | 1 / 86 / 0 | 0.96 |
| starfish | 4 | 4 | 4 | 87 | 1.12 | 1.06 | 0 / 87 / 0 | 0.99 |
| starfish | 4 | 4 | 6 | 87 | 0.62 | 0.56 | 1 / 86 / 0 | 1.00 |
| starfish | 4 | 4 | 8 | 87 | 0.00 | 0.00 | 0 / 87 / 0 | 0.98 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 0 | 508 | 1.53 | 1.41 | 185 / 323 / 0 | 0.97 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 2 | 508 | 1.38 | 1.22 | 188 / 320 / 0 | 0.95 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 4 | 508 | 0.94 | 0.80 | 173 / 335 / 0 | 0.95 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 6 | 508 | 0.34 | 0.20 | 120 / 388 / 0 | 0.93 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 8 | 508 | 0.00 | 0.00 | 52 / 456 / 0 | 0.96 |

## equal_k: {'k_rgb': {'red': 0.7667, 'green': 0.7667, 'blue': 0.7667}}

### A. Clean detection (boxes / animals / videos) and reporting rule

| class | main | this setting | rule met (main -> setting) |
|---|---|---|---|
| fish | 75 / 3 / 3 | 75 / 3 / 3 | yes -> yes |
| small_fish | 284 / 34 / 2 | 284 / 34 / 2 | no -> no |
| crab | 77 / 6 / 4 | 77 / 6 / 4 | yes -> yes |
| shrimp | 3 / 1 / 1 | 3 / 1 / 1 | no -> no |
| jellyfish | 9 / 2 / 2 | 9 / 2 / 2 | no -> no |
| starfish | 89 / 4 / 4 | 89 / 4 / 4 | yes -> yes |

Objects found clean in both runs: 537 (main 537, this setting 537).

### C. Objects found clean in both runs (patterns only; raw s not comparable)

| group | animals | videos | sigma | n | Spearman (rank agreement of loss s) |
|---|---:|---:|---:|---:|---:|
| fish | 3 | 3 | 0 | 75 | 0.72 |
| fish | 3 | 3 | 2 | 75 | 0.72 |
| fish | 3 | 3 | 4 | 75 | 0.80 |
| fish | 3 | 3 | 6 | 75 | 0.84 |
| fish | 3 | 3 | 8 | 75 | 0.86 |
| crab | 6 | 4 | 0 | 77 | 0.97 |
| crab | 6 | 4 | 2 | 77 | 0.94 |
| crab | 6 | 4 | 4 | 77 | 0.96 |
| crab | 6 | 4 | 6 | 77 | 0.95 |
| crab | 6 | 4 | 8 | 77 | 1.00 |
| starfish | 4 | 4 | 0 | 89 | 0.72 |
| starfish | 4 | 4 | 2 | 89 | 0.83 |
| starfish | 4 | 4 | 4 | 89 | 0.97 |
| starfish | 4 | 4 | 6 | 89 | 0.97 |
| starfish | 4 | 4 | 8 | 89 | 0.99 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 0 | 537 | 0.68 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 2 | 537 | 0.72 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 4 | 537 | 0.84 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 6 | 537 | 0.93 |
| all classes (pooled; dominated by small_fish) | 50 | 11 | 8 | 537 | 0.98 |

### Order of classes by pooled median loss s (highest first)

Pooled medians only; the videos of each class disagree, so this order does not hold for every video (see `results/analysis.md`).

| sigma | main | equal k_c |
|---:|---|---|
| 0 | starfish (1.56) > fish (1.19) > crab (1.09) | starfish (2.19) > fish (1.12) > crab (1.00) |
| 2 | starfish (1.47) > fish (1.19) > crab (1.00) | starfish (2.00) > fish (1.12) > crab (0.91) |
| 4 | fish (1.12) > starfish (1.12) > crab (0.69) | starfish (1.47) > fish (1.12) > crab (0.56) |
| 6 | fish (1.03) > starfish (0.62) > crab (0.22) | fish (1.06) > starfish (0.56) > crab (0.12) |
| 8 | fish (0.97) > crab (0.00) > starfish (0.00) | fish (0.97) > crab (0.00) > starfish (0.00) |

Check: lost_at_zero agrees for 2685 of 2685 shared (object, blur) pairs (expected: all, since s = 0 adds no murk).

