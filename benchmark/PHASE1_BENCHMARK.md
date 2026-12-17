# Phase 1 | Shared microscopy benchmark v2.0

## Quick start for a teammate

Run from the extracted bundle root with Python 3.12. No GPU or diffusion dependencies are needed for the shared tools. The bundle includes both datasets. Keep the two splits separate.

```bash
python3.12 -m venv .bench
source .bench/bin/activate
python -m pip install -r requirements-phase1.txt
sha256sum -c SHA256SUMS --quiet
python -m src.generate_phase1_dataset --verify-only
python -m unittest src.test_phase1
python -m src.evaluate_phase1 --baseline --split validation --output demo
python -m src.compare_phase1 demo --output demo/plots --examples
```

The example interpolates vertically between available measurements and fills remaining empty columns horizontally. At boundaries it repeats the closest observed value. It uses no target information. A complete run produces 1404 predictions in demo/reconstructions and twenty-seven rows in demo/summary.csv.

## Changes from v1.0

* Missing fractions 10–90% in 10% steps (v1.0: 20, 40, 60 and 90%). Twenty-seven conditions and 1404 examples per split (v1.0: twelve and 624).
* Same seeds, mask rules, scans and scorer. Masks are seeded per scan and pattern, independent of the fraction, so the 20, 40, 60 and 90% inputs, masks and manifest rows are byte-identical to v1.0. Scores at these levels stay comparable with v1.0 results.
* The controlled set is in dataset/phase1_v2. The comparison writes PNG plots only (v1.0: JPG, PNG and PDF).

## Question and experimental design

Compare the effect of mask geometry and severity while fixing the sample, mask and scoring function for every architecture. Keep preprocessing, weights, sampling and calibration fixed before evaluating test. Test images were used in earlier experiments. Treat these as repeated benchmark measurements, not a new independent cohort.

| Benchmark | Dataset root | Examples per split | Interpretation |
|---|---|---:|---|
| A | dataset | 156 | Original three mixed variants per scan, 5–50% missing |
| B | dataset/phase1_v2 | 1404 | Twenty-seven controlled conditions per scan |

Both use the same 52 validation and 52 test scans, with different acquisition groups between splits. Timestamped validation scans are from 16 June 2020 and test scans from 4 June 2020. Keep the original numbered TIFF assignments. Benchmark A uses the original scar.py files. The distributed copy uses portable source basenames. Its three variants draw one to three methods from lines, regular rows, random rows and pixel runs. Use A for continuity with earlier results. Compare B at fixed missing fractions. The EDM training range was 5–50%, so 60–90% test extrapolation in mask coverage. Models trained on 20–80% are extrapolated at 10% and 90%. These are static reconstruction experiments. Pixel savings alone do not measure microscope speedup.

## Reproduce the controlled inputs

```bash
python -m src.generate_phase1_dataset --source dataset/clean --output regenerated --generate-previews
diff dataset/phase1_v2/scarred/test/manifest.csv regenerated/scarred/test/manifest.csv
python -m src.generate_phase1_dataset --output regenerated --verify-only --package
```

Use a fresh output directory. Defaults are the canonical settings. The command records arguments in benchmark_config.json. A changed output location changes this metadata file. Compare manifests and individual image hashes for reproduction. New mask rules or scoring conventions require a new version. Do not mix variants between teams.

| Missing | Missing pixels | Removed rows for row masks | Retained rows |
|---|---:|---:|---:|
| 10% | 6000 | 20 | 180 |
| 20% | 12000 | 40 | 160 |
| 30% | 18000 | 60 | 140 |
| 40% | 24000 | 80 | 120 |
| 50% | 30000 | 100 | 100 |
| 60% | 36000 | 120 | 80 |
| 70% | 42000 | 140 | 60 |
| 80% | 48000 | 160 | 40 |
| 90% | 54000 | 180 | 20 |

The first eight hex digits of SHA-256 over UTF-8 `base|split|filename|pattern|variant` seed NumPy PCG64. Validation base is 2 and test base is 3. Variant is 0. A placement is one mask applied to a clean image. The 32 EDM draws all reconstruct that same placement.

* Regular rows remove indices floor((i + 0.5) × 200 / k), for i from 0 to k−1 and k missing rows. Every level from 10% to 90% removes exactly k = 2 × percent rows, with gaps between removed rows differing by at most one. Regular masks need not be nested.
* Random rows take the first k entries of a permutation of all 200 rows.
* Horizontal runs partition each row into 5–20 pixel segments with a possibly shorter last segment. Shuffle the segments, concatenate their indices and remove the first requested number of pixels. Adjacent runs can merge. Unlike the starter random-gap function this enforces exact coverage.
* Random row and run masks are nested across severities. Each condition has one placement per scan. Use previews/validation.jpg for a visual check. Rows correspond to the three patterns above and columns progress from 10% to 90% in 10% steps.

## File contract and model integration

Under either root, clean/SPLIT contains the targets. In scarred/SPLIT/manifest.csv, output and mask resolve relative to the manifest. Source resolves by basename under clean/SPLIT. The controlled manifest adds sample_id, split, target_coverage and missing_pixels to the original label, variant, seed, coverage, shape, dtype, fill and JSON specs. Use the complete output stem as prediction ID, including any inner dots. One file per ID is required.

Images are 200 rows × 300 columns. The damaged image has zero at missing pixels. Use the explicit mask because a measured zero is valid. The loader converts nonzero mask bytes to True for missing. Some architectures expect the inverse.

```python
from pathlib import Path
import numpy as np
import tifffile
from src.evaluate_phase1 import inputs

def export(predict, split, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, x, missing, _, _ in inputs(Path("dataset/phase1_v2"), split):
        estimate = np.asarray(predict(x.astype(np.float32)/65535, missing))
        assert estimate.shape == x.shape and np.isfinite(estimate).all()
        result = np.rint(65535*np.clip(estimate, 0, 1)).astype(np.uint16)
        result[~missing] = x[~missing]
        tifffile.imwrite(destination / (name + ".tiff"), result)
```

Supply your own predict function returning a normalised 2D image. Never read hidden targets during inference. Optional uncertainty must be a nonnegative finite float32 standard deviation in **original intensity units**, saved with np.save under the same stem plus .npy. Multiply normalised standard deviations by 65535. Do not supply variance or confidence scores as standard deviation.

```bash
python -m src.evaluate_phase1 --split validation --recon modelB/validation/reconstructions --model-name ModelB --output modelB/validation/evaluation
python -m src.compare_phase1 demo modelB/validation/evaluation --output comparisons/validation --examples
```

Repeat with test after freezing choices. For A add --dataset dataset to evaluation and use a separate output directory. For probabilistic predictions add --uncertainty PATH and optionally --raw-uncertainty PATH. Keep distinct model names. Run examples from the same directory used for evaluation so run.json paths resolve. Send per_image.csv, summary.csv, run.json, runtime details and optionally the predictions for shared panels.

## EDM reproduction in the training repository

The portable package omits model weights and training code. In the original ML environment use the width-64 EMA 0.999 checkpoint at update 52000. Use the following commands once per benchmark.

```bash
bash phase1_edm.sh dataset results/phase1/legacy_edm
bash phase1_score.sh dataset results/phase1/legacy_edm EDM
bash phase1_edm.sh dataset/phase1_v2 results/phase1/edm
bash phase1_score.sh dataset/phase1_v2 results/phase1/edm EDM
```

Each run uses sample mean and unbiased sample SD from 32 draws, 24 steps, sigma maximum 5, rho 7, BF16, batch 8 and sampling seed 20000. Keep manifest order and batch size fixed because draw seeds depend on batch index. GPU results may vary across hardware. Fit one multiplier per benchmark from validation only. Divide the 90th percentile of absolute error divided by max(SD, 1e-6) by 1.645 in normalised units. Apply the same floor and frozen scale on test. This pooled fit gives more weight to images with more hidden pixels. Condition-wise coverage can differ from 90%.

## Reading the results

Use the shared scorer on saved TIFFs for every model. The fixed range is 1 after division by 65535. This differs from the standalone evaluator's image-dependent default. Avoid mixing results from floating predictions before quantisation with these exported scores.

* Primary pooled MSE is total squared error divided by total missing pixels. Mean PSNR averages individual −10 log10(MSE) values. It cannot be derived from pooled MSE. Lower MAE and maximum error are also better.
* SSIM averages the local SSIM map at masked centres. Neighbourhoods include measured values. Pearson and gradient correlation compare masked intensity and gradient magnitude. Higher is better. Undefined correlations can occur for flat regions. Summary statistics omit NaNs.
* Distribution distance uses Wasserstein distance on hidden intensities. Spectrum error compares full reconstructed and target radial spectra. Lower is better. Full-image reference metrics include the copied observations.
* Uncertainty Pearson compares SD with absolute error. Coverage measures the fraction inside central Gaussian intervals at 50, 80, 90 and 95%. Calibration error is mean absolute deviation from those levels. Risk is MSE among the lowest-SD pixels retained at each 10% increment. A rising curve suggests the model can identify harder regions.
* Per-image CSV preserves mask and target fingerprints. Summary CSV includes mean, population SD and median. Comparison rejects unmatched fingerprints. Paired CSV uses first model minus each other model, averaging within source before resampling 52 sources 2000 times with seed 42. Bounds are the 2.5th and 97.5th percentiles. Correlated frames limit generalisation beyond these acquisitions.
* Comparison panels include the first source across conditions and best, middle and worst cases by mean model MSE. The crop centres on a strong target gradient. Error and SD panels share the 99.5th percentile colour limit. Matched PNG plots and CSV tables are written together.
* Report device, precision, parameter count, batch size, warm-up, sampling steps, latency and peak memory. Compare speed only on matched hardware. Distinguish batch throughput per image from single-image latency.

## Troubleshooting and handoff

A checksum failure means the copy differs from the distribution. Extract a fresh copy. A changed-observation error usually means the missing mask was inverted or intensities were rescaled. Missing predictions commonly result from dropping parts of dotted filenames. Flat uncertainty maps cannot rank errors. Inspect the raw map and units before interpreting coverage. Keep the original masks, score every row, and retain version, seeds, environment and checkpoint identity alongside results.
