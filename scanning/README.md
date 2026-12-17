# Scan loop: choosing which rows to scan (downstream task)

This package simulates a microscope that scans a **sequence of frames** and can measure only
N of the 200 rows per frame. A model fills in the unscanned rows and, through its std, says
where it is unsure. The next frame then scans the rows the model was least sure about.

You can run the same loop on your own model and put your results next to the U-Net results in
the same figures.

- **B, `scanning.simulate`** (the downstream task): runs the loop over a sequence and compares
  the std-driven selection with random and evenly spaced rows.
- **`scanning.compare`**: puts several B runs (one per model) into one set of figures.
- **A, `scanning.frame_change`** (optional check): does the std of frame t still rank the rows
  of frame t+1? It gives the argument for why the loop can work.
- **C, `scanning.score_check`** (diagnostic only, not needed): checks whether the error seen on a
  scanned row has the size of the line std.

All commands run from the repository root. Paths in configs are relative to it.

## 1. The loop

For each budget N (default 50, 75 and 100 rows, i.e. 25 / 37.5 / 50 % of the rows):

1. Frame 0: N random rows. These are the same for every rule.
2. The model predicts the frame from its scanned rows and returns a mean and a calibrated std.
3. Row scores are updated. An unscanned row gets its **line std**, `sqrt(mean over the row of
   std^2)`. A scanned row keeps its earlier score times `decay` (0.9). So a row the model was
   very unsure about may be scanned in several frames in a row, but it drops out after a few
   scans. A score of 0 for scanned rows would make the loop alternate between two sets of rows.
4. The next frame's rows are chosen from information up to the current frame only, never from
   ground truth:
   - `std_grid`: the method. Half of N (`grid_share`) go on an evenly spaced grid that shifts
     by one row per frame; the rest are the off-grid rows with the highest scores. The grid
     prevents large gaps: without it, all rows go to the uncertain region and the model fails
     in the gaps.
   - `random`: N new random rows per frame (seeded).
   - `regular`: N evenly spaced rows, offset by one row per frame.

In all outputs `std_grid` is named by the config key `method_label`, e.g. `unet`; set it to your
model's name. The seeds do not depend on the label.

Why it can work (script A, test sequence 2020-06-04): the ranking of the rows by line std
barely changes between neighbouring frames (Spearman 0.91 to 0.96 at lag 1, against 0.72 to 0.82
for frames at least 15 apart). The std of frame t-1 ranks the true errors of frame t about as
well as the std of frame t itself.

## 2. Setup

Branch `Var_Unet` of the team repository. Python 3.12 with `venv/requirements.txt`,
`venv/requirements-ml.txt` and `pyyaml` (tests: `pytest`).

Data: the sequences come from `dataset/data_analysis/split_manifest.csv` (in
`data_analysis.zip`) and the clean frames in `dataset/clean/test/` and `dataset/clean/val/`.
Unzip `dataset/data_analysis/data_analysis.zip`, `dataset/clean/test/test.zip` and
`dataset/clean/val/validation.zip` in their folders. The manifest names the split `val`, so the
folder must be `dataset/clean/val` (not `validation`).

| Sequence | Group in the manifest | Frames | Use |
|---|---|---|---|
| test | `date:2020-06-04` (default) | 43 | results |
| val | `date:2020-06-16` | 44 | choices (e.g. the method was chosen here) |

Check: `python -m pytest -q tests/test_scanning.py` (CPU, under a minute).

## 3. Plug in your model

The scripts call a **predictor**: any object with an attribute `device` and a method
`predict(x) -> (mean, std)`.

- `x`: float tensor `[B, 2, 200, 300]` on `device`. Channel 0 is the frame with unscanned rows
  set to 0; channel 1 is the observed mask (**1 = scanned**). Values are in normalised units
  (raw / 65535).
- `mean`, `std`: tensors `[B, 200, 300]` in normalised units. Give the **uncalibrated** std;
  the scripts multiply it by the calibration scale. `std` may be None; then only `random` and
  `regular` run.

The simplest way is a per-image function in the convention of the team benchmark
(`PHASE1_BENCHMARK.md`, "File contract and model integration"), wrapped by
`FunctionPredictor`:

```python
# my_models/edm_scan.py (anywhere importable from the repository root)
import numpy as np
from scanning.inference import FunctionPredictor

def make_predictor(device, checkpoint):
    model = load_my_model(checkpoint, device)          # your code

    def fill(image, missing):
        # image: [200, 300] float32, raw / 65535, unscanned rows are 0
        # missing: [200, 300] bool, True = not measured (as in the benchmark)
        mean, std = model.sample_mean_std(image, missing)   # your code, e.g. 32 draws
        return mean, std            # both [200, 300], normalised units (NOT x 65535)

    return FunctionPredictor(fill)
```

Note: in the benchmark files the std is saved in raw units (x 65535); here it is in normalised
units. For faster runs, write a class with a batched `predict(x)` instead (see the `Predictor`
protocol and `UNetPredictor` in `scanning/inference.py`).

Config: copy `configs/scan/simulate.yaml`, for example to `configs/scan/simulate_edm.yaml`, and
change three things:

```yaml
model:
  predictor: my_models.edm_scan:make_predictor   # <module>:<factory>, called with device=...
  kwargs:
    checkpoint: path/to/weights.pt                 # passed to the factory
calibration:
  scale: 1.0          # your std multiplier fitted on validation (benchmark: q90(|e|/sd)/1.645)
method_label: edm     # your model's name in all outputs
```

Use `scale: 1.0` if your std is already calibrated. Do not fit the scale on the test sequence.
Leave `budgets` and `seed` as they are, so your run can be compared with the U-Net runs
(`rules`, `decay` and `grid_share` should stay as well, to run the same method).

## 4. Run B

```bash
python -m scanning.simulate --config configs/scan/simulate_edm.yaml                 # test
python -m scanning.simulate --config configs/scan/simulate_edm.yaml \
    --set sequence.group=date:2020-06-16                                            # val
```

- A run makes (frames) x (budgets) x (rules) x (repeats) predictions, about 1160 on the test
  sequence with the defaults. The U-Net takes about 5 min on one GPU. For a slow model use
  `--set repeats=1`; the comparison still works.
- `--max-frames 5` gives a smoke run; `--device cpu` runs on the CPU.
- `--set batch_size=...` sets the number of images per `predict` call.
- Output: `runs/<timestamp>_scan_<date>/`.

| File | Content |
|---|---|
| `frames.csv` | one row per budget, rule, repeat and frame: MSE, PSNR, SSIM, Pearson on the unscanned rows; MSE of the whole image (measured rows pasted); coverage_90 of the std; mean line std; share of rows also scanned in the previous frame; longest time a row has gone unscanned; frame gap |
| `summary.csv` / `.json` | mean over frames 1..T-1 per budget and rule, 95 % bootstrap interval over frames, paired difference of the MSE to `random` and `regular` (`rel_diff_regular` = mean MSE / mean MSE of regular - 1) |
| `history.npz` | scanned rows `[repeats, frames, 200]` per `<name>_n<N>` |
| `panel.npz` | data of the panel figures (used by `scanning.compare`) |
| `figures/comparison.png` | PSNR and SSIM vs budget, MSE bars labelled with the change vs regular ("n.s." if the interval contains 0) |
| `figures/mse_vs_frame.png` | MSE on the unscanned rows along the sequence, one panel per budget |
| `figures/scan_history.png` | scanned rows (black) per frame, budget `figure_budget`: do the rows rotate? |
| `figures/panel_n<N>.png` | middle frame of the sequence: truth, scanned rows, reconstruction, std, abs. error; std and error on one colour scale |
| `config.yaml`, `meta.json` | resolved config, environment, frames, calibration scale |

## 5. Compare with the U-Net results

The U-Net scan runs are in the repository (branch `Var_Unet`, model
`runs/2026-12-16_203044_gaussian_w64_2080`, `last.pt`, calibration scale 0.920):

| Sequence | U-Net run |
|---|---|
| test `2020-06-04` | `runs/2026-12-17_133108_scan_2020-06-04` |
| val `2020-06-16` | `runs/2026-12-17_133158_scan_2020-06-16` |

Run the comparison once per sequence, U-Net run first:

```bash
python -m scanning.compare runs/2026-12-17_133108_scan_2020-06-04 runs/<your run, test>
python -m scanning.compare runs/2026-12-17_133158_scan_2020-06-16 runs/<your run, val>
python -m scanning.compare runs/2026-12-17_133108_scan_2020-06-04 runs/<your run, test> \
    --baselines all
```

This needs no model, GPU or dataset. Output: `runs/<timestamp>_scan_compare_<date>/` with
`comparison.png`, `mse_vs_frame.png`, `scan_history.png` and `panel_n<N>.png` (one line, bar or
row per model), a combined `summary.csv` (column `model`) and `compare.json`.

- The runs must have the same frames, budgets and seed (checked). `repeats` may differ.
- `--baselines first` (default) shows `random` and `regular` of the first run only.
  `--baselines all` shows them for every model, as `random (<model>)` and `regular (<model>)`,
  in that model's colour (random dashed, regular dotted). How well random or regular rows are
  filled in depends on the model.
- The bar labels in `comparison.png` always compare a method with `regular` rows filled in by
  **the same model**.
- `--labels a b` renames the models if two runs have the same `method_label`.

## 6. Script A (optional)

```bash
python -m scanning.frame_change --config configs/scan/frame_change_edm.yaml
```

Make the config from `configs/scan/frame_change.yaml` with the same `model` and `calibration`
sections as above. A uses one fixed random row set per budget and predicts every frame of the
sequence. The figure `argument.png` shows whether the line-std ranking of a frame persists into
the next frames, well above the reference of far-apart frames. Other outputs: `pairs.csv`,
`frames.csv`, `summary.json`, `metrics_vs_frame.png`, `row_rasters.png`,
`top_overlap_vs_lag.png`, `strip.png`. Without a std, A gives only the image-change metrics.

## 7. Limits

- One test sequence (43 frames, one day), and its frames are correlated. The bootstrap
  intervals are over frames of this sequence only.
- Frame numbers have gaps (a step spans 1 to 4 scan intervals of 500 s). The gaps are recorded
  in `frames.csv`, not corrected for.
- `decay` (0.9) and `grid_share` (0.5) were set by argument, not tuned. The method was chosen
  on the val sequence.
- The model's std drives the selection, so a model with a poorly ranked std may do worse than
  `regular` while having a better reconstruction.
