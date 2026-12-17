# N1_calibration

Share of missing pixels whose error lies within the calibrated 90 % interval
(|error| <= 1.645 std), benchmark test split. Target 0.9 (dotted). Each model's std is
scaled by one factor fitted on its validation split. Diffusion 70/80 % (open markers): the
teammate's separate mask set.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only N1`) from:

- `results/benchmark/unet_v2_test_comparison.csv`
- `results/benchmark/edm_mask_metrics_all_levels.csv`
