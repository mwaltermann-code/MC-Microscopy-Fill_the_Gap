# scanning/: choosing which rows to scan

This package simulates a microscope that scans a **sequence of frames** and can measure only
N of the 200 rows per frame. A reconstruction model fills in the unscanned rows, and its std
says where it is unsure. The rows of the next frame are chosen from that std.

| Module | Purpose |
|---|---|
| `scanning.simulate` | the scan loop: runs a model over a sequence with several row-selection rules |
| `scanning.compare` | puts several `simulate` runs (one per model) into one set of figures and one table |
| `scanning.frame_change` | check: does the std of frame t still rank the rows of frame t+1? |
| `scanning.score_check` | diagnostic: does the error seen on a scanned row have the size of its line std? |

All commands run from the repository root, and the paths in the configs are relative to it.
The data come from `python -m data.download`; the model weights are described in the main
README.

## The loop

For each budget N (50, 75 and 100 rows, i.e. 25 / 37.5 / 50 % of the rows):

1. Frame 0: N random rows, the same for every rule.
2. The model predicts the frame from its scanned rows and returns a mean and a calibrated std.
3. Row scores are updated. An unscanned row gets its **line std**, `sqrt(mean over the row of
   std^2)`. A scanned row keeps its earlier score times `decay` (0.9). So a row with a very
   uncertain reconstruction may be scanned in several frames in a row, but it drops out after
   a few scans. (A score of 0 for scanned rows would make the loop alternate between two sets
   of rows.)
4. The next frame's rows are chosen from information up to the current frame only, never from
   the ground truth:
   - `std_grid` (std-guided): half of N (`grid_share`) go on an evenly spaced grid that shifts
     by one row per frame; the rest are the off-grid rows with the highest scores. The grid
     prevents large gaps: with std alone, all rows go to the uncertain region and the
     reconstruction fails in the gaps.
   - `random`: N new random rows per frame (seeded).
   - `regular`: N evenly spaced rows, offset by one row per frame.

In all outputs `std_grid` is named by the config key `method_label` (`unet`, `edm`). The
rule was selected on the validation sequence; `decay` and `grid_share` were set, not tuned.

## Sequences

| Sequence | Group in `dataset/split_manifest.csv` | Frames | Use |
|---|---|---|---|
| test | `date:2020-06-04` (default) | 43 | reported results |
| validation | `date:2020-06-16` | 44 | choice of the selection rule |

## Commands behind the reported results

```bash
# scan loop, U-Net and diffusion model (test; add --set sequence.group=date:2020-06-16 for validation)
python -m scanning.simulate --config configs/scan/simulate.yaml
python -m scanning.simulate --config configs/scan/simulate_edm.yaml
# combined table and figures (from the saved runs; no model, GPU or dataset needed)
python -m scanning.compare results/scanning/unet_test results/scanning/edm_test --baselines all
python -m scanning.compare results/scanning/unet_val results/scanning/edm_val --baselines all
# frame-change check (U-Net)
python -m scanning.frame_change --config configs/scan/frame_change.yaml
```

The saved outputs are in `results/scanning/` and `results/frame_change/` (see
`results/MANIFEST.md`). A U-Net run takes about 5 min on one GPU. A diffusion run takes much
longer, because each prediction needs 32 samples. Options: `--set repeats=1`,
`--max-frames 5` (smoke run), `--device cpu`, `--set batch_size=...`. New runs are written to
`runs/<timestamp>_scan_<sequence>/`.

## Outputs of `scanning.simulate`

| File | Content |
|---|---|
| `frames.csv` | one row per budget, rule, repeat and frame. On the unscanned rows: MSE, PSNR, SSIM, Pearson. Also: MSE of the whole image, coverage_90 of the std, mean line std, share of rows also scanned in the previous frame, longest time a row went unscanned, frame gap |
| `summary.csv` / `.json` | mean over frames 1..T-1 per budget and rule, with a 95 % bootstrap interval over frames, and the paired difference of the MSE to `random` and `regular` (`rel_diff_regular` = mean MSE / mean MSE of regular - 1) |
| `history.npz` | scanned rows `[repeats, frames, 200]` per `<rule>_n<N>` |
| `panel.npz` | one frame (the middle one): truth, and for each rule and budget the scanned rows, mean and std |
| `figures/` | PSNR/SSIM vs budget, MSE per frame, scan history, panels |
| `config.yaml`, `meta.json` | resolved config; environment, frames, calibration scale |

`scanning.compare` checks that the runs have the same frames, budgets and seed. With
`--baselines all` it shows `random` and `regular` for every model, because how well these rows
are filled in depends on the model. Changes are always stated relative to `regular` rows
filled in by **the same model**.

## Using another model

The scripts call a **predictor**: any object with an attribute `device` and a method
`predict(x) -> (mean, std)`.

- `x`: float tensor `[B, 2, 200, 300]` on `device`. Channel 0 is the frame with the unscanned
  rows set to 0; channel 1 is the observed mask (**1 = scanned**). Values are in normalised
  units (raw / 65535).
- `mean`, `std`: tensors `[B, 200, 300]` in normalised units. The std is **uncalibrated**; the
  scripts multiply it by the calibration scale. `std` may be None; then only `random` and
  `regular` run.

`UNetPredictor` (`scanning/inference.py`) and `EDMPredictor`
(`models/diffusion/scan_predictor.py`) are the two implementations used here. A per-image
function `fill(image, missing) -> mean` or `(mean, std)` (`missing` True = not measured, as in
the benchmark) can be wrapped with `FunctionPredictor`. In the config the model is given as
`predictor: <module>:<factory>` with `kwargs`, and the calibration as `scale: <number>` or
`from: <file>.json`. Do not fit the scale on the test sequence.

## Limits

- One test sequence (43 frames from one day) with correlated frames. The bootstrap intervals
  are over the frames of this sequence only.
- Frame numbers have gaps (a step spans 1 to 4 scan intervals of 500 s). The gaps are recorded
  in `frames.csv`, not corrected for.
- The model's std drives the selection, so a model with a poorly ranked std can do worse than
  `regular` while reconstructing better.
