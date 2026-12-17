# benchmark/: reconstruction benchmark v2

A fixed set of masked images on which every reconstruction method is scored with the same
masks, targets and metrics. Full description: [`PHASE1_BENCHMARK.md`](PHASE1_BENCHMARK.md).

- **B (controlled, main benchmark):** `dataset/phase1_v2`, 52 validation and 52 test images x
  3 mask patterns (regular rows, random rows, horizontal pixel runs) x 9 levels (10-90 %
  missing pixels), 1404 images per split. The levels 20/40/60/90 % are byte-identical to
  benchmark v1.
- **A (mixed):** `dataset/{clean,scarred}`, the fixed masked val/test sets of `data/` (5-50 %
  missing, 156 images per split).
- Scorer `src/evaluate_phase1.py` (masked PSNR, SSIM, coverage of the 90 % interval and more,
  built on the starter-kit `src/evaluate.py`), linear-interpolation baseline, comparison
  tables and plots `src/compare_phase1.py`, generator `src/generate_phase1_dataset.py`.

`SHA256SUMS` lists every file of the bundle, data included. The data are not committed; build
them from the repository root after `python -m data.download`:

```bash
python -m scripts.build_benchmark      # writes benchmark/dataset/ and checks SHA256SUMS
```

The benchmark tools run from inside `benchmark/`:

```bash
cd benchmark
python -m src.generate_phase1_dataset --verify-only
python -m src.evaluate_phase1 --baseline --split validation --output demo
python -m src.compare_phase1 demo --output demo/plots --examples
```

To score a model: write one uint16 TIFF per manifest row (`scarred/<split>/manifest.csv`,
output stem as file name), with the measured pixels unchanged, and optionally a float32 std map
(`.npy`, raw intensity units). A nonzero mask means missing; images are divided by 65535.
Keep the ground truth out of inference. The U-Net export does this
(`evaluation/README.md`).
