# Fill the gaps: probabilistic SICM inpainting and scan prediction

Machine Learning for Microscopy Hackathon 3, challenge 1.2 (Jülich site).

Scanning probe microscopes record an image row by row, so every row that is skipped saves
measurement time. This repository contains two models that fill in the missing pixels of
scanning ion conductance microscopy (SICM) height maps and return a per-pixel standard
deviation (std) with each reconstruction: a U-Net with a mean and a variance head, and a
conditional diffusion model (EDM). A simulated scan loop then uses the std of one frame to
choose which rows of the next frame to measure.

- **Overview with all results:** [`notebook/overview.ipynb`](notebook/overview.ipynb) (stored
  outputs; runs without GPU, data or weights)
- **Two-page summary and slides:** [`docs/summary.pdf`](docs/summary.pdf),
  [`docs/slides.pdf`](docs/slides.pdf)
- **Model weights:** [GitHub release v1.0](https://github.com/mwaltermann-code/MC-Microscopy-Fill_the_Gap/releases/tag/v1.0)
  (see [`weights/README.md`](weights/README.md))

## Results

- **Reconstruction:** the U-Net beats linear interpolation in all 27 test conditions of the
  benchmark (3 mask patterns, 10-90 % missing pixels), by 0.65 to 5.4 dB PSNR. Over the 12
  conditions evaluated for both models, the test PSNR / SSIM is 38.03 dB / 0.977 for the U-Net,
  36.92 dB / 0.929 for the diffusion model and 36.01 dB / 0.968 for linear interpolation.
- **Uncertainty:** after one global scale fitted on validation, the U-Net's 90 % intervals hold
  93-97 % of the test errors up to 60 % missing pixels, but only 77-86 % at 90 %.
- **Scanning:** with the U-Net, the std-guided row selection lowers the error on the unscanned
  rows of the test sequence by 30, 36 and 49 % against a regular grid (50, 75 and 100 of 200
  rows) and by 60-65 % against random rows. With the diffusion model it beats random rows at
  every budget, but the regular grid only at 100 rows on test.

## Install

Python 3.11 or later; a GPU is needed for training and inference only.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"
# or the exact versions the tests passed with (Python 3.12, Linux, CUDA 13 wheels):
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

## Quickstart

All commands run from the repository root.

```bash
# 1. Without data or weights: open the notebook, or rebuild every figure from results/
jupyter lab notebook/overview.ipynb
python -m scripts.make_figures

# 2. Data: download the SICM images from Zenodo, build the splits and the benchmark
python -m data.download
python -m scripts.build_benchmark
pytest

# 3. Weights from the release (see weights/README.md), then for example
python -m evaluation.export_phase1 --run weights/unet_w64_2080 \
    --benchmark benchmark/dataset/phase1_v2 --split test --checkpoint last
python -m scanning.simulate --config configs/scan/simulate.yaml
```

New outputs are written to `runs/` (git-ignored). The command behind every reported number is
listed in [`results/MANIFEST.md`](results/MANIFEST.md) and in the README of each folder.

## Folder map

| Folder | Content |
|---|---|
| [`data/`](data/README.md) | Zenodo download, dataset splits, damage generator, PyTorch datasets, mask sampler |
| [`models/`](models/README.md) | U-Net (`models/unet/`) and diffusion model (`models/diffusion/`) |
| [`training/`](training/README.md) | U-Net training, sweeps, fixed evaluation sets |
| [`evaluation/`](evaluation/README.md) | prediction, std calibration, scoring, benchmark export |
| [`benchmark/`](benchmark/README.md) | reconstruction benchmark v2: generator, scorer, comparison, checksums |
| [`scanning/`](scanning/README.md) | scan-loop simulation, row-selection rules, frame-change check |
| [`configs/`](configs/README.md) | every config behind a reported result |
| [`results/`](results/MANIFEST.md) | small outputs of the final runs, with the command for each |
| [`figures/`](figures/README.md) | all figures and tables, made from `results/` only |
| [`scripts/`](scripts/README.md) | figures, examples, weight export, benchmark rebuild, timing |
| [`weights/`](weights/README.md) | where the released weights go |
| `notebook/` | overview notebook |
| `docs/` | summary, slides, diffusion model notes ([`DIFFUSION_EDM.md`](docs/DIFFUSION_EDM.md)) |
| `tests/` | `pytest` suite (needs the data of quickstart step 2) |

## Credits

Aly Elzoghol, Rohan Nolson Thekkekunnel and Manuel Waltermann, IAS-9, Forschungszentrum
Jülich.

`data/scar.py`, `evaluation/evaluate.py` and `benchmark/src/evaluate.py` are copied unchanged
from the challenge starter kit,
[KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy)
(MIT).

## Data

Z. Ayar, M. Penedo, J. Shi, B. Drake, G. Fantner, *SICM images dataset*, Zenodo record
[24306933](https://zenodo.org/records/24306933), 2025, CC BY-SA 4.0,
doi:[10.1002/smtd.202501080](https://doi.org/10.1002/smtd.202501080). The images are not part
of this repository; `python -m data.download` fetches them and checks the checksum.

## Licence

MIT, see [`LICENSE`](LICENSE) (includes the starter-kit notice).
