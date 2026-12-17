# configs/: configs behind the reported results

Paths inside the configs are relative to the repository root. Single values can be changed on
the command line with `--set section.key=value`.

| Config | Used by | Purpose |
|---|---|---|
| `gaussian_w64_2080.yaml` | `training.train`, `training.make_fixed_set` | released U-Net: width 64, mean + detached variance head, 150 epochs, masks with 20-80 % missing |
| `dry_run.yaml` | `training.train`, `training.sweep` | base config of the early sweep (5-50 % masks) |
| `sweeps/early_sweep.yaml` | `training.sweep` | early sweep of width, learning rate and output head |
| `scan/simulate.yaml` | `scanning.simulate` | scan loop with the U-Net (budgets 50/75/100 rows, 3 repeats) |
| `scan/simulate_edm.yaml` | `scanning.simulate` | the same with the diffusion model (32 samples) |
| `scan/frame_change.yaml` | `scanning.frame_change` | frame-change check with the U-Net |
| `scan/score_check.yaml` | `scanning.score_check` | diagnostic: error on scanned rows vs their line std |

The scan configs run on the test sequence; add `--set sequence.group=date:2020-06-16` for the
validation sequence. They read the released weights from `weights/` and the std scales from
`results/benchmark/*_calibration.json`. The diffusion model is trained with command-line
arguments instead of a config (see `models/README.md`).
