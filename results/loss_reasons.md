# Why objects count as lost at their breaking point (main run, 'break' rows)

Each object was re-detected at its s_break. Hit rule: right class, confidence >= 0.25, IoU >= 0.5. 'box off target' = only a same-class box with IoU 0.1-0.5. lost_at_zero and survives_max rows are not included.

Reproducibility: 1789 of 1804 objects are again not hit at their stored s_break (15 hit).

| class | animals | videos | sigma | breaks | wrong class | box off target | taken by another object | no detection nearby |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fish | 3 | 3 | 0 | 73 | 33% | 30% | 0% | 37% |
| fish | 3 | 3 | 2 | 71 | 37% | 25% | 0% | 38% |
| fish | 3 | 3 | 4 | 68 | 46% | 19% | 0% | 34% |
| fish | 3 | 3 | 6 | 63 | 48% | 22% | 0% | 29% |
| fish | 3 | 3 | 8 | 55 | 49% | 25% | 0% | 24% |
| fish | 3 | 3 | all | 330 | 42% | 25% | 0% | 33% |
| crab | 6 | 4 | 0 | 75 | 0% | 0% | 0% | 100% |
| crab | 6 | 4 | 2 | 74 | 0% | 0% | 0% | 100% |
| crab | 6 | 4 | 4 | 72 | 0% | 0% | 0% | 100% |
| crab | 6 | 4 | 6 | 54 | 0% | 0% | 0% | 98% |
| crab | 6 | 4 | 8 | 3 | 0% | 0% | 0% | 100% |
| crab | 6 | 4 | all | 278 | 0% | 0% | 0% | 100% |
| starfish | 4 | 4 | 0 | 89 | 0% | 0% | 0% | 99% |
| starfish | 4 | 4 | 2 | 84 | 1% | 0% | 0% | 99% |
| starfish | 4 | 4 | 4 | 84 | 4% | 0% | 0% | 94% |
| starfish | 4 | 4 | 6 | 82 | 2% | 0% | 0% | 96% |
| starfish | 4 | 4 | 8 | 36 | 6% | 0% | 0% | 92% |
| starfish | 4 | 4 | all | 375 | 2% | 0% | 0% | 97% |
| all classes pooled (dominated by small_fish) | 50 | 11 | 0 | 469 | 7% | 26% | 1% | 65% |
| all classes pooled (dominated by small_fish) | 50 | 11 | 2 | 447 | 7% | 23% | 1% | 68% |
| all classes pooled (dominated by small_fish) | 50 | 11 | 4 | 414 | 9% | 20% | 1% | 68% |
| all classes pooled (dominated by small_fish) | 50 | 11 | 6 | 329 | 10% | 15% | 1% | 73% |
| all classes pooled (dominated by small_fish) | 50 | 11 | 8 | 145 | 21% | 14% | 0% | 63% |
| all classes pooled (dominated by small_fish) | 50 | 11 | all | 1804 | 9% | 21% | 1% | 68% |

Box off target includes 13 losses (by class: fish 12, small_fish 1) where another-class box also overlaps with IoU >= 0.5; they count as box off target because the right-class box is there but falls just short. `loss_reasons.csv` lists both IoUs per loss.

Wrong class: which class the overlapping box was given

- fish: crab 67, shrimp 40, small_fish 21, jellyfish 10
- crab: none
- starfish: crab 6, fish 2

The 15 objects hit again here were predicted one image at a time; the main run predicted in batches. Rerunning the batched search as in the main run reproduces the stored s_break for 15 of 15: batch size changes the GPU's numbers slightly, which flips detections sitting right at a threshold.
