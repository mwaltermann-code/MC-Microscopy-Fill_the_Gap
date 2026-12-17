# models/: the two reconstruction models

Both models take a damaged 200 x 300 height map and its mask, and return a mean and a
per-pixel std for the missing pixels. Measured pixels are kept unchanged.

| | U-Net (`models/unet/`) | Diffusion model (`models/diffusion/`) |
|---|---|---|
| Architecture | U-Net, width 64, mean head + detached log-variance head | conditional EDM, U-Net denoiser (width 64) with self-attention at the bottleneck |
| Parameters | 19.6 M | 13.0 M |
| Std from | one forward pass | 32 samples of 24 steps |
| Training masks | 20-80 % missing, 1-3 combined damage types | 5-50 % challenge masks, then fine-tuned at 60-90 % (rows or pixel runs) |
| Training | `training/` | `models/diffusion/train.py` |
| Released weights | `weights/unet_w64_2080/` | `weights/edm_w64_mask60_90/` |

## U-Net

`prob_unet.py` holds one class `ProbUNet` with three output modes: `mean` (MSE only),
`gaussian` (mean and log-variance; the released model) and `prob` (a probabilistic U-Net with a
global latent vector). The variance head sees a detached copy of the features, so the
likelihood loss does not degrade the mean. Training, configs and evaluation:
[`training/README.md`](../training/README.md), [`evaluation/README.md`](../evaluation/README.md).

## Diffusion model

| File | Purpose |
|---|---|
| `model.py` | `MicroscopyEDM`: denoiser, EDM training loss, sampler that writes the measured pixels back after every step |
| `train.py` | training with EMA, periodic validation, `best.pt` / `latest.pt` |
| `controlled.py` | exact-fraction training masks and the fixed validation subset for the fine-tuning stage |
| `infer.py` | reconstructions, std maps, metrics; `--calibrate` fits the std scale on validation |
| `scan_predictor.py` | `EDMPredictor` for the scan loop (`scanning/`) |
| `tracking.py` | training history and figures per run |
| `EDM_schematic.pdf` | schematic of the model |

Model contract, sanity run and inference outputs: [`docs/DIFFUSION_EDM.md`](../docs/DIFFUSION_EDM.md).

The released model was trained in three chained runs (arguments of each in
`results/training/<run>/arguments.json`):

```bash
# 1. 30k updates on challenge masks with 5-50 % missing pixels
python -m models.diffusion.train --dataset-root dataset --output runs/edm-width64-bs16 \
    --base-width 64 --batch-size 16
# 2. continued to 60k updates with EMA decay 0.999
python -m models.diffusion.train --dataset-root dataset --output runs/edm-w64-ema999-60k \
    --base-width 64 --batch-size 16 --max-updates 60000 --ema-decay 0.999 \
    --resume runs/edm-width64-bs16/latest.pt
# 3. fine-tuned for 30k updates at 60-90 % missing pixels (best checkpoint: update 28000)
python -m models.diffusion.train --dataset-root dataset --output runs/edm-w64-mask60-90 \
    --base-width 64 --batch-size 16 --ema-decay 0.999 --learning-rate 5e-5 \
    --initialize-from runs/edm-w64-ema999-60k/best.pt \
    --mask-strategy controlled --min-coverage 0.6 --max-coverage 0.9 \
    --validation-manifest benchmark/dataset/phase1_v2/scarred/validation/manifest.csv \
    --validation-fractions 60 90
```

Stage 3 originally read the benchmark v1 manifest; its 60 and 90 % rows are byte-identical to
those of v2. The three runs took about 6.9 h in total on one RTX PRO 6000 Blackwell GPU.
