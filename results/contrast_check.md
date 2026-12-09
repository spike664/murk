# Rough real-water check: recall by background contrast (untouched test frames)

**This is not validation.** Contrast thirds are made of largely different videos, and other things differ between videos (animals, camera position, light, time of day). It only shows whether real low-contrast frames go in the same direction as the simulator.

- Frames with labelled objects: 1850 from 12 videos; 5695 labelled boxes.
- Background RMS contrast = standard deviation of grey levels (0-1) outside all labelled boxes. Thirds: low <= 0.1777 < middle <= 0.1968 < high.
- Recall = share of labelled boxes hit (right class, confidence >= 0.25, IoU >= 0.5).

## Frames and videos per third

| third | frames | videos | videos with most of their frames in this third |
|---|---:|---:|---|
| low contrast | 617 | 5 | 3 |
| middle | 616 | 9 | 3 |
| high contrast | 617 | 7 | 6 |

On average 84% of a video's frames fall in a single third, so thirds mostly separate videos, not water conditions within a video.

## Recall by third

| group | third | boxes | animals | videos | recall |
|---|---|---:|---:|---:|---:|
| fish | low contrast | 331 | 2 | 2 | 0.90 |
| fish | middle | 97 | 2 | 2 | 0.79 |
| fish | high contrast | 0 | 0 | 0 | - |
| crab | low contrast | 1198 | 7 | 3 | 0.06 |
| crab | middle | 376 | 7 | 4 | 0.27 |
| crab | high contrast | 380 | 5 | 3 | 0.57 |
| starfish | low contrast | 35 | 1 | 1 | 1.00 |
| starfish | middle | 489 | 8 | 5 | 0.76 |
| starfish | high contrast | 658 | 6 | 3 | 0.07 |
| all classes pooled (largest: crab 1954, small_fish 1928 of 5695 boxes) | low contrast | 1652 | 12 | 5 | 0.25 |
| all classes pooled (largest: crab 1954, small_fish 1928 of 5695 boxes) | middle | 1828 | 47 | 9 | 0.66 |
| all classes pooled (largest: crab 1954, small_fish 1928 of 5695 boxes) | high contrast | 2215 | 50 | 7 | 0.48 |
