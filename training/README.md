# training/: training the U-Net

| Module | Purpose |
|---|---|
| `train.py` | entry point: trains `ProbUNet` (`models/unet/`) in mode `mean`, `gaussian` or `prob` |
| `config.py` | loads a YAML config; `--set section.key=value` overrides single values |
| `data.py` | datasets and loaders: on-the-fly masks for training, fixed sets for validation |
| `losses.py` | MSE, Gaussian / Laplace negative log-likelihood, KL term (`prob` mode) |
| `make_fixed_set.py` | writes a fixed evaluation set with the training masks of a config |
| `sweep.py` | runs a list of training runs one after another and summarises them |
| `check_loader.py`, `check_masks.py` | checks of loader throughput and of the training masks |
| `run_dir.py` | run directories with `meta.json` (git commit, environment, command) |

## Commands behind the released model

```bash
# fixed set for checkpoint selection (156 masked val images, 20-80 % missing)
python -m training.make_fixed_set --config configs/gaussian_w64_2080.yaml \
    --source val --name val_2080 --variants 3 --seed 5
# training: 150 epochs, about 1.8 h on one RTX 3090
python -m training.train --config configs/gaussian_w64_2080.yaml --slug gaussian_w64_2080
```

The run writes `runs/<timestamp>_gaussian_w64_2080/` with `config.yaml`, `metrics.csv` (per
epoch), `train_log.csv` (per step), `checkpoints/{last,best}.pt` and figures. The released
weights are `checkpoints/last.pt` of this run (epoch 150), exported without optimizer state by
`python -m scripts.export_weights`. Its records are in `results/training/unet_w64_2080/`.

The early sweep of width, learning rate and output head (5-50 % masks):
`python -m training.sweep --plan configs/sweeps/early_sweep.yaml` (about 9.5 h; results in
`results/training/unet_early_sweep.csv`).

Smoke run: add `--max-steps 5 --max-val-batches 2 --runs-dir /tmp/smoke_runs` to any training
command. Data: `python -m data.download` first.
