# N6_training_curves

Validation PSNR during training. U-Net: fixed val set with 20-80 % masks,
every epoch. Diffusion: three chained runs (5-50 % masks, resumed run, fine-tune at
60-90 % evaluated on benchmark v1 validation at 60/90 %); the validation sets differ
between the runs, so values are comparable only within a run.

Made by `scripts/make_figures.py` (`python -m scripts.make_figures --only N6`) from:

- `results/training/unet_w64_2080/metrics.csv`
- `results/training/edm-*/validation_history.csv`
