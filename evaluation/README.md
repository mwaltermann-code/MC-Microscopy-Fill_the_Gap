# evaluation/: prediction, calibration, scoring

| Module | Purpose |
|---|---|
| `predict.py` | entry point: predicts a val or test set with a trained U-Net, fits the std scale on val, writes reconstructions and std maps, scores them |
| `export_phase1.py` | entry point: writes U-Net predictions in the format of the benchmark (`benchmark/`) and fits the std scale on the benchmark's validation split |
| `evaluate.py` | scorer of the challenge starter kit (copied unchanged, MIT, Kalinin Group); used by `predict.py` |
| `plots.py` | figures for training and evaluation runs |

All metrics are computed on the missing pixels only. The std is calibrated by one global factor
`s`, fitted on validation so that 90 % of the errors lie within 1.645 x s x std; the same factor
is used for test.

## Commands behind the benchmark numbers of the U-Net

```bash
# 1. export (repeat with --split validation); prints the scoring command of step 2
python -m evaluation.export_phase1 --run weights/unet_w64_2080 \
    --benchmark benchmark/dataset/phase1_v2 --split test --checkpoint last
# 2. score, from benchmark/ (paths as printed by step 1)
cd benchmark
python -m src.evaluate_phase1 --dataset dataset/phase1_v2 --split test \
    --recon <export>/reconstructions --uncertainty <export>/uncertainty \
    --raw-uncertainty <export>/uncertainty_raw --model-name <slug> --output <export>/evaluation
# 3. linear-interpolation baseline and comparison
python -m src.evaluate_phase1 --baseline --split test --output demo
python -m src.compare_phase1 demo <export>/evaluation --output comparisons/test --examples
```

Outputs: `runs/<timestamp>_phase1_<slug>_<split>/` with `reconstructions/`, `uncertainty/`
(calibrated std), `uncertainty_raw/`, `calibration.json` and, after scoring, `evaluation/`.
The comparison tables are saved as `results/benchmark/unet_v2_{validation,test}_{comparison,paired}.csv`,
the scale (0.920) as `results/benchmark/unet_calibration.json`. The diffusion model is
evaluated with `python -m models.diffusion.infer` (see `results/MANIFEST.md`).

Evaluation on the fixed masked sets of `dataset/` (5-50 % missing):
`python -m evaluation.predict --run weights/unet_w64_2080 --split test --checkpoint last`.
