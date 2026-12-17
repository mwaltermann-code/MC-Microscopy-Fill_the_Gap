# F3_psnr_vs_masking

Masked PSNR on the benchmark test split (52 images per point) vs share of
missing pixels, per mask pattern. U-Net and linear interpolation: benchmark v2 (10-90 %).
Diffusion model ("Severe"): the teammate's evaluation at 20/40/60/90 % (benchmark v1, masks
and targets byte-identical to the v2 levels) and at 70/80 % (open markers; the teammate's
separate set, identity with v2 not checked). Each model is shown with its own evaluation;
the models differ in training data and setup (table T1).

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F3`) from:

- `results/benchmark/unet_v2_test_comparison.csv`
- `results/benchmark/edm_mask_metrics_all_levels.csv`
