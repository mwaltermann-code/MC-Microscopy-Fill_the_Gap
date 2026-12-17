# Diffusion inpainting

This repository includes a native-PyTorch, mask-conditioned EDM for the
single-channel 200×300 dataset. It uses dynamic training damage and fixed
validation/test manifests. Checked-in ZIP archives are extracted safely and
idempotently on first use; existing extracted files are never overwritten.

## Model contract

Loader-facing tensors remain in `[0, 1]`:

- `target`, `damaged`, and `missing_mask`: `[B, 1, 200, 300]`;
- `missing_mask == 1` identifies pixels reconstructed by diffusion;
- the model reflect-pads to 200×304 internally and crops before returning;
- measured pixels are copied back after every sampling update.

The main API is implemented in `src/diffusion/model.py`:

```python
loss = model.training_loss(target, damaged, missing_mask)
denoised = model.denoise(noisy_model_space, sigma, damaged_model_space, missing_mask)
samples = model.sample(damaged, missing_mask, steps=24, seeds=range(8))
```

`sample` returns `[samples, batch, 1, 200, 300]` in `[0, 1]`.
`denoise` is the lower-level exception: its image arguments and result use
the internal `[-1, 1]` diffusion convention.

## Sanity run

Verify the optimization path by overfitting eight fixed examples:

```bash
python -m src.diffusion.train \
    --dataset-root dataset \
    --output runs/edm-overfit \
    --overfit-samples 8 \
    --batch-size 8 \
    --max-updates 1000 \
    --validation-interval 250 \
    --validation-limit 16
```

## Full training

The default command uses the width-48, bottleneck-attention architecture,
BF16, EMA, and the settings in the challenge plan:

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.diffusion.train \
    --dataset-root dataset \
    --output runs/edm-width48
```

Useful controlled variants are:

```bash
CUDA_VISIBLE_DEVICES=1 python -m src.diffusion.train --dataset-root dataset \
    --output runs/edm-width64 --base-width 64
CUDA_VISIBLE_DEVICES=2 python -m src.diffusion.train --dataset-root dataset \
    --output runs/edm-no-attention --no-attention
CUDA_VISIBLE_DEVICES=3 python -m src.diffusion.train --dataset-root dataset \
    --output runs/edm-seed2 --seed 2
```

Each run writes `latest.pt`, the best EMA checkpoint as `best.pt`, and
the resolved arguments. Resume only with matching architecture options:

```bash
python -m src.diffusion.train --dataset-root dataset --output runs/edm-width48 \
    --resume runs/edm-width48/latest.pt
```

## Validation calibration and test export

Fit uncertainty calibration on validation data:

```bash
python -m src.diffusion.infer \
    --checkpoint runs/edm-width48/best.pt \
    --dataset-root dataset \
    --split validation \
    --calibrate
```

Then apply exactly that scale to test data:

```bash
python -m src.diffusion.infer \
    --checkpoint runs/edm-width48/best.pt \
    --dataset-root dataset \
    --split test \
    --calibration-json runs/edm-width48/validation/uncertainty_calibration.json
```

Inference writes:

- `reconstructions/*.tiff`: ensemble means in unsigned 16-bit units;
- `uncertainty/*.npy`: calibrated standard deviations in 16-bit intensity units;
- `metrics.csv` and `summary.json`: challenge metrics;
- optional individual TIFF samples when `--save-individual` is supplied.

The reconstruction stems match the fixed scar manifest, so the outputs can
also be checked with `evaluate.py`.

Controlled scan-efficiency curves use clean validation images and generate
uniformly spaced row masks in memory. Run the four retained-row budgets with:

```bash
for fraction in 0.75 0.50 0.33 0.25; do
    python -m src.diffusion.infer --checkpoint runs/edm-width48/best.pt \
        --dataset-root dataset --split validation --retained-rows "$fraction" \
        --calibration-json runs/edm-width48/validation/uncertainty_calibration.json
done
```

These runs never write new damaged inputs into the dataset.

## Focused tests

```bash
python -m pytest -q src/diffusion/test_model.py src/test_data_pipeline.py
```

For quick CLI checks, use `--limit` during inference and
`--validation-limit` during training. These options are for debugging only,
not model selection.

## Monitoring and comparing experiments

Use a distinct output directory per experiment. The width-48 and width-64
commands above enable tracking automatically. Install the updated ML requirements
with `uv pip install -r venv/requirements-ml.txt`. From the project root run
`tensorboard --logdir runs` and open http://localhost:6006.

- `training_history.csv` records interval mean loss, pre-clipping gradient norm
  and learning rate every 25 updates and at the final update.
- `validation_history.csv` records EMA validation every 1,000 updates and at
  the final update. The checkpoint criterion is pooled missing-pixel MSE on
  [0, 1], with spectrum error breaking ties. Other metrics including PSNR
  and SSIM are image averages. Inference reports errors in 16-bit intensity
  units, so its MSE is on a different scale.
- At validation, `plots/*.jpg` refreshes and `visualizations/step_*.jpg`
  shows the first validation example. Sample standard deviation is uncalibrated.
  Use at least two validation samples for meaningful uncertainty.
- `run_summary.json`, `runs/comparison.md` and `runs/comparison.csv` refresh
  after validation. The reports combine sibling runs, with validation scores
  from each run's best checkpoint, cumulative elapsed seconds through validation
  and peak PyTorch allocated GPU memory in MiB. Default validation and test
  inference directories contribute split-prefixed metrics to the CSV. Run
  inference after training finishes to evaluate the final best checkpoint.
- Resume with matching options and the same output directory. CSV entries
  beyond the restored step are discarded. Keep separate folders for new runs.
  The checkpoints remain at the run root.
