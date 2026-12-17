# F2_reconstruction_example

Reconstruction of one test scan (026.gwy (2).tiff) with
random rows at 60 % missing (benchmark v2). Rows:
U-Net (one forward pass, std scale 0.920) and diffusion
model (mean and std of 32 samples, std scale 1.896).
Std and |error| share one colour scale per column (normalised units, 99th percentile as
maximum). Below the means: masked PSNR and the share of missing pixels with
|error| <= 1.645 std on this image only; benchmark averages are in F3 and N1.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only F2`) from:

- `results/examples/examples.npz`
- `results/examples/examples.json`
