# figures/: all figures and tables

Made by `python -m scripts.make_figures` from `results/` alone (no data, weights or GPU);
`--only F2 F4` rebuilds single figures. Each figure is saved as PDF and PNG with a sidecar
`.md` that holds its caption, the script and the result files it was made from.

| Figure | Content |
|---|---|
| F1 | data and mask types: one test image, the three benchmark patterns, training masks of both models |
| F2 | reconstruction of one test image by both models: mean, std, error |
| F3 | masked PSNR vs share of missing pixels per pattern (U-Net, diffusion, linear) |
| F4 | scan simulation: masked MSE per budget and rule, test and validation sequence |
| F5 | scan panel: one test frame at 75 rows, scanned rows and reconstructions |
| N1 | coverage of the calibrated 90 % interval vs share of missing pixels |
| N2 | validation minus test PSNR per level |
| N3 | frame-change check: does the std of one frame rank the rows of a later frame? |
| N4 | masked MSE per frame of the test sequence |
| N5 | rows scanned per frame, per rule |
| N6 | validation PSNR during training, both models |
| T1 | table: the two models compared (`T1_models.md`) |
| T2 | table: early U-Net sweep (`T2_unet_early_sweep.md`) |

F1 and F2 read `results/examples/`, written by `python -m scripts.make_examples` (runs both
models; needs data and weights).
