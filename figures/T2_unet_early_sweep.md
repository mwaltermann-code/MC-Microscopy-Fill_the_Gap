# T2_unet_early_sweep

| group | mode | width | lr | epochs | runs | val_mse_min | val_mse_max | val_psnr_min_db | val_psnr_max_db | note |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | mean | 32 | 3e-4 | 50 | 3 | 4.1e-05 | 4.43e-05 | 43.53 | 43.88 | seed spread (seeds 1-3); reference |
| A2 | mean | 32 | 1e-3 | 50 | 1 | 4.11e-05 | 4.11e-05 |  |  | tie with the seed spread |
| A2 | mean | 32 | 1e-4 | 50 | 1 | 6.07e-05 | 6.07e-05 | 42.17 | 42.17 | clearly worse |
| A2 | mean | 48 | 3e-4 / 1e-3 | 50 | 2 | 3.89e-05 | 3.93e-05 |  |  | borderline (~44.1 dB) |
| A2 | mean | 48 | 1e-4 | 50 | 1 | 4.84e-05 | 4.84e-05 |  |  | clearly worse |
| A2 | mean | 64 | 3e-4 | 50 | 1 | 3.72e-05 | 3.72e-05 | 44.29 | 44.29 | clearly better |
| A2 | mean | 64 | 1e-3 | 50 | 1 | 3.62e-05 | 3.62e-05 | 44.41 | 44.41 | clearly better |
| A3 | mean | 32 |  | 150 | 1 | 3.74e-05 | 3.74e-05 |  |  | best epoch 92; last epoch 4.08e-5 |
| A3 | mean | 64 |  | 150 | 1 | 3.41e-05 | 3.41e-05 | 44.67 | 44.67 | best epoch 100; last epoch 44.37 dB |
| B | gaussian | 32 |  | 50 | 1 | 4.44e-05 | 4.44e-05 |  |  | variance head detached; tie |
| B | prob | 32 |  | 50 | 6 | 4e-05 | 4.26e-05 |  |  | beta {1; 0.1; 0.01} x latent_dim {2; 6}; latent unused (KL 0.0008-0.19) |

Made by `scripts/make_figures.py` from `results/training/unet_early_sweep.csv` (numbers recorded by hand from the sweep's summary, which was not kept; config `configs/sweeps/early_sweep.yaml`). Early sweep at 5-50 % masks, not the final model.
