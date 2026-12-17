# Adaptive scanning with EDM Severe and U-Net

Metrics cover unmeasured pixels after the shared first frame. Negative differences favor adaptive scanning over each model's own baseline. Intervals use 2,000 bootstrap resamples of correlated frames from one day per split.

## Validation (44 frames)
[Combined results](2026-12-17_151836_scan_compare_2020-06-16/summary.csv) · [Figures](2026-12-17_151836_scan_compare_2020-06-16/figures/)

| Rows | Model | MSE | PSNR (dB) | SSIM | Pearson | 90% coverage | MSE vs random | MSE vs regular (95% CI) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | unet | 2.0528e-05 | 47.34 | 0.9887 | 0.9980 | 90.0% | -40.7% | +4.4% (-17.2%, +23.4%) |
| 50 | edm_severe | 0.00012936 | 38.91 | 0.9109 | 0.9969 | 84.3% | -30.2% | +64.1% (+56.8%, +69.2%) |
| 75 | unet | 1.2936e-05 | 49.21 | 0.9937 | 0.9985 | 93.0% | -45.3% | -25.8% (-45.4%, -5.9%) |
| 75 | edm_severe | 6.1024e-05 | 42.24 | 0.9577 | 0.9980 | 95.8% | -28.6% | +64.2% (+57.7%, +70.8%) |
| 100 | unet | 1.1811e-05 | 50.00 | 0.9955 | 0.9982 | 94.3% | -40.6% | -26.9% (-43.5%, -7.0%) |
| 100 | edm_severe | 2.8777e-05 | 45.53 | 0.9840 | 0.9987 | 98.8% | -37.2% | +30.6% (+14.5%, +42.6%) |

- At 50 rows, adaptive EDM MSE was +530.2% relative to adaptive U-Net.
- At 75 rows, adaptive EDM MSE was +371.8% relative to adaptive U-Net.
- At 100 rows, adaptive EDM MSE was +143.6% relative to adaptive U-Net.

## Test (43 frames)
[Combined results](2026-12-17_151954_scan_compare_2020-06-04/summary.csv) · [Figures](2026-12-17_151954_scan_compare_2020-06-04/figures/)

| Rows | Model | MSE | PSNR (dB) | SSIM | Pearson | 90% coverage | MSE vs random | MSE vs regular (95% CI) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | unet | 8.7609e-05 | 40.69 | 0.9821 | 0.9897 | 91.2% | -65.3% | -30.4% (-36.3%, -23.4%) |
| 50 | edm_severe | 0.00025941 | 35.90 | 0.8641 | 0.9871 | 80.8% | -45.1% | +26.7% (+21.1%, +32.2%) |
| 75 | unet | 6.6031e-05 | 42.01 | 0.9892 | 0.9915 | 92.8% | -60.0% | -36.2% (-43.1%, -28.3%) |
| 75 | edm_severe | 0.00013737 | 38.70 | 0.9322 | 0.9893 | 95.6% | -46.6% | -1.5% (-8.5%, +6.0%) |
| 100 | unet | 5.003e-05 | 43.32 | 0.9933 | 0.9919 | 95.5% | -63.8% | -48.9% (-54.4%, -42.8%) |
| 100 | edm_severe | 7.3408e-05 | 41.42 | 0.9711 | 0.9910 | 98.6% | -58.6% | -29.9% (-34.7%, -24.4%) |

- At 50 rows, adaptive EDM MSE was +196.1% relative to adaptive U-Net.
- At 75 rows, adaptive EDM MSE was +108.0% relative to adaptive U-Net.
- At 100 rows, adaptive EDM MSE was +46.7% relative to adaptive U-Net.

