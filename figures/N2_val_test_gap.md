# N2_val_test_gap

Masked PSNR on the validation split minus the test split, mean over the three
mask patterns. U-Net (6.8-7.3 dB) and linear interpolation (5.3-6.7 dB) have a similar gap at
every level, so for them it comes mostly from the images of the two splits. The diffusion
model's gap falls from 7.1 dB at 20 % to 2.8 dB at 90 % (70/80 %: the teammate's separate
mask set); the cause is not known.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only N2`) from:

- `results/benchmark/unet_v2_validation_comparison.csv`
- `results/benchmark/unet_v2_test_comparison.csv`
- `results/benchmark/edm_mask_metrics_all_levels.csv`
