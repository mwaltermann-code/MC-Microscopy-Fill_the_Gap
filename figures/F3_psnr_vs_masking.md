# F3_psnr_vs_masking

Masked PSNR on the benchmark test split (52 images per point) vs share of
missing pixels, per mask pattern. U-Net and linear interpolation: benchmark v2 (10-90 %).
Diffusion model: evaluated at 20/40/60/90 % (the same masks and targets as these benchmark
v2 levels) and at 70/80 %; the other levels were not run because sampling is slow. 70/80 %
(open markers): a separately generated mask set with the same patterns; whether it equals the
benchmark v2 masks at these levels was not checked. The models differ in training data and
setup (table T1).

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F3`) from:

- `results/benchmark/unet_v2_test_comparison.csv`
- `results/benchmark/edm_benchmark_metrics.csv`
