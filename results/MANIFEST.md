# results/: small outputs of the final runs

Every number in the summary, slides and notebook comes from a file in this folder, and
`python -m scripts.make_figures` builds all figures in `figures/` from here alone.

The runs themselves were made in the team's working repository during the hackathon, before
this public repository existed. Two branches are involved: `Var_Unet` (U-Net, scan loop,
benchmark v2) and `Diffusion` (diffusion model, at commit `ad0ac23`). The commit noted in each
run's own metadata is given below. All runs were marked "dirty" (uncommitted changes in the
working tree, mostly untracked data folders). The files were copied unchanged with three
exceptions: renamed on copy, unzipped (`edm_mask_metrics_all_levels.csv`), or with the
teammate's machine-specific absolute path prefix removed (two files, marked below).

All paths and commands below are written for this repository's layout. They are
equivalent to the commands that were run in the team repository.

## benchmark/: reconstruction benchmark (team benchmark v2; `benchmark/`)

| File | Source | How it was made |
|---|---|---|
| `unet_v2_validation_comparison.csv`, `unet_v2_validation_paired.csv` | `phase1_team_v2/comparisons/validation/{comparison,paired}.csv` (`Var_Unet`, 2026-12-16) | U-Net vs linear interpolation, 3 patterns x 10-90 %, 52 images each. Export: `python -m evaluation.export_phase1 --run weights/unet_w64_2080 --benchmark benchmark/dataset/phase1_v2 --split validation --checkpoint last`; then, from `benchmark/`: the printed `python -m src.evaluate_phase1 ...`, `python -m src.evaluate_phase1 --baseline --split validation --output demo`, `python -m src.compare_phase1 demo <export>/evaluation --output comparisons/validation --examples` |
| `unet_v2_test_comparison.csv`, `unet_v2_test_paired.csv` | `phase1_team_v2/comparisons/test/` (run once, 2026-12-16 23:01) | Same with `--split test` (baseline folder `demo_test`) |
| `unet_calibration.json` | `runs/2026-12-16_224612_phase1_gaussian_w64_2080_validation/calibration.json` | U-Net std scale 0.920, fitted on benchmark validation (by the export above) |
| `unet_inference_time.json` | workspace `results/unet_inference_time.json`, 2026-12-17 | `python -m scripts.time_unet_inference --out results/benchmark/unet_inference_time.json` (RTX 3090) |
| `edm_mask_metrics_all_levels.csv` | `results/phase1b/team_report/mask_dashboard.zip` (`Diffusion` ad0ac23), unzipped | Teammate's per-condition metrics: 3 models (Original, Moderate, Severe; the final model is **Severe**) x validation/test x 3 patterns x 20/40/60/70/80/90 %. 20/40/60/90 % use benchmark v1, whose masks and targets are byte-identical to these levels of v2. 70/80 % use the teammate's separate set `phase1_extra78`; whether it equals the v2 levels was not checked |
| `edm_controlled_{validation,test}_summary.json`, `edm_mixed_{validation,test}_summary.json` | `results/phase1b/severe/{controlled,mixed}/<split>/summary.json` (`Diffusion`) | Pooled EDM numbers: controlled = benchmark patterns; mixed = challenge-style 5-50 % masks |
| `edm_calibration.json` | `results/phase1b/severe/controlled/validation/uncertainty_calibration.json` (`Diffusion`) | EDM std scale 1.896, fitted on validation |
| `edm_runtime_{validation,test}.json` | `results/phase1b/severe/controlled/<split>/runtime.json` (`Diffusion`) | EDM inference time (RTX PRO 6000 Blackwell, 32 samples, batch 8) |
| `edm_severe_config.json` | `results/phase1b/severe/config.json` (`Diffusion`) | Settings of the final EDM model. **Absolute path prefix removed** |

## training/: training records

| File | Source |
|---|---|
| `unet_w64_2080/{config.yaml,metrics.csv,train_log.csv}` | `runs/2026-12-16_203044_gaussian_w64_2080/` (`Var_Unet` 61ee506). Command: `python -m training.train --config configs/gaussian_w64_2080.yaml --slug gaussian_w64_2080` |
| `edm-width64-bs16/`, `edm-w64-ema999-60k/`, `edm-w64-mask60-90/` (`arguments.json`, `run_summary.json`, `training_history.csv`, `validation_history.csv`) | `runs/<run>/` (`Diffusion` ad0ac23). The three chained EDM runs. The final model is `edm-w64-mask60-90`, whose `arguments.json` has the **absolute path prefix removed**. Training arguments are in each `arguments.json` (`python -m models.diffusion.train ...`) |
| `night1_sweep_transcribed.csv` | **Transcribed by hand from the project log** (2026-12-16). The sweep's own `summary.csv` was deleted on that day. It is an early sweep at 5-50 % masks, not the final model |

## scanning/: scan-loop simulation (test sequence 2020-06-04, val sequence 2020-06-16)

| Folder | Source | Command |
|---|---|---|
| `unet_test/` | `runs/2026-12-17_133108_scan_2020-06-04/` (`Var_Unet` e40a101) | `python -m scanning.simulate --config configs/scan/simulate.yaml` |
| `unet_val/` | `runs/2026-12-17_133158_scan_2020-06-16/` (`Var_Unet` e40a101) | same with `--set sequence.group=date:2020-06-16` |
| `edm_test/` | `runs/2026-12-17_135602_edm_severe/2026-12-17_135918_scan_2020-06-04/` (`Diffusion` ad0ac23; run by the teammate at 857c649) | `python -m scanning.simulate --config configs/scan/simulate_edm.yaml` |
| `edm_val/` | `.../2026-12-17_135609_scan_2020-06-16/` (`Diffusion`) | same with `--set sequence.group=date:2020-06-16` |
| `compare_test/`, `compare_val/` (`summary.csv`, `compare.json`) | `.../2026-12-17_151954_scan_compare_2020-06-04/`, `.../2026-12-17_151836_scan_compare_2020-06-16/` (`Diffusion`) | `python -m scanning.compare <unet run> <edm run> --labels unet edm_severe --baselines all`. The U-Net rows equal `unet_*/summary.csv` |
| `edm_REPORT.md` | `runs/2026-12-17_135602_edm_severe/REPORT.md` (`Diffusion`) | Teammate's notes on the EDM scan runs |

Each run folder holds `summary.csv`/`summary.json` (per budget and rule, with bootstrap
intervals), `frames.csv` (per frame and repeat), `config.yaml`, `panel.npz` (one frame,
all budgets and rules) and `history.npz` (rows scanned per frame). Budgets are 50/75/100 of
200 rows, there are 3 repeats, and the seed is 0.

## frame_change/: frame-change check (U-Net)

| Folder | Source | Command |
|---|---|---|
| `test/` | `runs/2026-12-17_093131_frame_change_2020-06-04/` (`Var_Unet` 225e631) | `python -m scanning.frame_change --config configs/scan/frame_change.yaml` |
| `val/` | `runs/2026-12-17_093243_frame_change_2020-06-16/` (`Var_Unet` 225e631) | same with `--set sequence.group=date:2020-06-16` |

## examples/ and weights.json: made in this repository

| File | Command |
|---|---|
| `examples/examples.npz`, `examples/examples.json` | `python -m scripts.make_examples` (released weights, RTX 3090; bf16 sampling of the EDM is not bit-reproducible across GPUs) |
| `weights.json` | `python -m scripts.export_weights --unet <team repo>/runs/2026-12-16_203044_gaussian_w64_2080/checkpoints/last.pt --edm <team repo>/runs/edm-w64-mask60-90/best.pt` (sizes, SHA-256 and parameter counts of the released weights) |

Checks of the released weights (2026-12-17):
- U-Net: re-running the test export with `weights/unet_w64_2080` gave all 1404
  reconstructions and std maps byte-identical to the original export, with the same
  calibration scale 0.9201.
- EDM: the exported weights are tensor-identical to the `ema` weights of the source checkpoint
  (SHA-256 checked). Sampling the first 8 test images of benchmark v1 with the teammate's seeds
  reproduced the teammate's raw std maps: regular rows 20/40 % almost exactly, the other
  conditions with a correlation of 0.90-0.95 and a mean std within 5 %. The rest of the gap is
  bf16 sampling on a different GPU.
