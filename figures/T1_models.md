# T1_models

| Model | U-Net (ours) | Diffusion (EDM, teammate) |
|---|---|---|
| Output | mean + std in one forward pass | mean + std of 32 samples (24 steps) |
| Parameters | 19.6 M | 13.0 M |
| Training masks | 20-80 %, 1-3 combined types (rows, pixel runs, lines; blobs, lakes from 50 %) | 5-50 % challenge masks, then fine-tuned at 60-90 %, one pattern (rows, pixel runs) |
| Training | 150 epochs, 1.8 h, RTX 3090 | 3 runs, 90k updates, ~6.9 h, RTX PRO 6000 Blackwell |
| Checkpoint | last epoch | best on validation at 60/90 % (update 28000) |
| Std calibration (scale) | 0.92 | 1.90 |
| Inference per image | 4.0 ms (batch 8, RTX 3090) | 4.18 s (batch 8, RTX PRO 6000) |
| Test PSNR / SSIM, 12 shared conditions | 38.03 dB / 0.977 | 36.92 dB / 0.929 |

Made by `scripts/make_figures.py` from `results/weights.json`, `results/benchmark/` (inference times, calibration, comparison CSVs) and `results/training/`. Shared conditions: 3 patterns x 20/40/60/90 % of the benchmark test split; linear interpolation: 36.01 dB / 0.968. EDM training time is the sum of the three runs' `elapsed_seconds`.
