# results/: outputs behind every reported number

The summary, slides and notebook take their numbers from this folder, and
`python -m scripts.make_figures` builds all of `figures/` from it alone. Each entry gives the
command that produces the file (run from the repository root).

The runs were made before the code was arranged in this repository's layout. File paths,
model labels and the config copies inside these files follow the current layout; no number
was changed. The `meta.json` of the scan runs holds the environment, settings and frames.

## benchmark/: reconstruction benchmark (`benchmark/`, Phase 1 v2)

52 images per split, 3 mask patterns (regular rows, random rows, pixel runs), 10-90 % missing.

| File | Content and command |
|---|---|
| `unet_v2_{validation,test}_comparison.csv`, `unet_v2_{validation,test}_paired.csv` | U-Net and linear interpolation, all 27 conditions per split; per-condition means and paired differences. Export `python -m evaluation.export_phase1 --run weights/unet_w64_2080 --benchmark benchmark/dataset/phase1_v2 --split <split> --checkpoint last`, then from `benchmark/`: the printed `python -m src.evaluate_phase1 ...`, the baseline `python -m src.evaluate_phase1 --baseline --split <split> --output demo`, and `python -m src.compare_phase1 demo <export>/evaluation --output comparisons/<split> --examples` |
| `unet_calibration.json` | U-Net std scale (0.920), fitted on the validation split by the export above |
| `unet_inference_time.json` | `python -m scripts.time_unet_inference --out results/benchmark/unet_inference_time.json` |
| `edm_benchmark_metrics.csv` | Diffusion model, per split, pattern and level (20/40/60/70/80/90 %). `python -m models.diffusion.infer --checkpoint weights/edm_w64_mask60_90/best.pt --samples 32 --calibration-json results/benchmark/edm_calibration.json ...`, scored with `benchmark/src/evaluate_phase1.py`. The levels 20/40/60/90 % use the same masks and targets as benchmark v2. The levels 70/80 % use a separately generated set with the same patterns, and whether it equals the v2 masks at these levels was not checked. The other levels were not run because sampling is slow |
| `edm_controlled_{validation,test}_summary.json` | Diffusion model, pooled over the 12 conditions at 20/40/60/90 % (624 images per split) |
| `edm_mixed_{validation,test}_summary.json` | Diffusion model on challenge-style masks with 5-50 % missing |
| `edm_calibration.json` | Diffusion std scale (1.896), fitted on the validation split (`infer --calibrate`) |
| `edm_runtime_{validation,test}.json` | Diffusion inference time (32 samples, batch 8, RTX PRO 6000 Blackwell) |

## training/

| File | Content |
|---|---|
| `unet_w64_2080/` | `config.yaml`, `metrics.csv` (per epoch), `train_log.csv` (per step) of the final U-Net: `python -m training.train --config configs/gaussian_w64_2080.yaml --slug gaussian_w64_2080` |
| `edm-width64-bs16/`, `edm-w64-ema999-60k/`, `edm-w64-mask60-90/` | The three chained diffusion training runs: 30k updates at 5-50 % masks; continued to 60k with EMA 0.999; fine-tuned for 30k updates at 60-90 % (final model, best checkpoint at update 28000). Each run has `arguments.json` (all arguments of `python -m models.diffusion.train`), `run_summary.json`, `training_history.csv` and `validation_history.csv` |
| `unet_early_sweep.csv` | Early U-Net sweep (width, learning rate, output head; 5-50 % masks; `configs/sweeps/early_sweep.yaml`). The numbers were recorded by hand from the sweep's summary, which was not kept |

## scanning/: scan-loop simulation (`scanning/README.md`)

| Folder | Command |
|---|---|
| `unet_test/`, `unet_val/` | `python -m scanning.simulate --config configs/scan/simulate.yaml` (validation: `--set sequence.group=date:2020-06-16`) |
| `edm_test/`, `edm_val/` | `python -m scanning.simulate --config configs/scan/simulate_edm.yaml` (same option) |
| `compare_test/`, `compare_val/` | `python -m scanning.compare results/scanning/unet_<split> results/scanning/edm_<split> --baselines all` (`summary.csv`, `compare.json`) |

Settings: test sequence of 43 frames, validation sequence of 44 frames; budgets 50/75/100 of
200 rows; 3 repeats; seed 0. Each run folder holds `summary.csv`/`.json`, `frames.csv`,
`config.yaml`, `meta.json`, `panel.npz` and `history.npz`.

## frame_change/: frame-change check (U-Net)

| Folder | Command |
|---|---|
| `test/`, `val/` | `python -m scanning.frame_change --config configs/scan/frame_change.yaml` (validation: `--set sequence.group=date:2020-06-16`) |

## examples/ and weights.json

| File | Command |
|---|---|
| `examples/examples.npz`, `examples.json` | `python -m scripts.make_examples` (both models on one test image; bf16 sampling of the diffusion model is not bit-reproducible across GPUs) |
| `weights.json` | `python -m scripts.export_weights --unet <U-Net training run>/checkpoints/last.pt --edm <EDM training run>/best.pt`: sizes, SHA-256 and parameter counts of the released weights |

Checks of the released weights:
- **U-Net:** the test export with `weights/unet_w64_2080` reproduces all 1404 reconstructions
  and std maps of the reported evaluation byte for byte (calibration scale 0.9201).
- **Diffusion:** the weights are tensor-identical to the EMA weights of the training
  checkpoint. Sampling 8 test images with the evaluation seeds reproduces the reported raw
  std maps: almost exactly at regular rows 20/40 %, elsewhere with a correlation of
  0.90-0.95 and a mean within 5 %. The remaining difference comes from bf16 sampling on a
  different GPU.
