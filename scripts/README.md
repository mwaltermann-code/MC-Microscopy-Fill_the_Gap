# scripts/: figures, examples, weights, benchmark data

Run from the repository root as `python -m scripts.<name>`.

| Script | Purpose | Needs |
|---|---|---|
| `make_figures` | every figure and table in `figures/` from `results/` | nothing else |
| `make_examples` | runs both models on one test image (random rows, 60 % missing) and writes `results/examples/` for F1 and F2 | data, weights, GPU |
| `build_benchmark` | rebuilds `benchmark/dataset/` from `dataset/` and checks it against `benchmark/SHA256SUMS` | `python -m data.download` |
| `export_weights` | writes the released weights from the training checkpoints (U-Net without optimizer state; diffusion EMA weights and model config) and `results/weights.json` | training checkpoints |
| `time_unet_inference` | U-Net inference time per image (`results/benchmark/unet_inference_time.json`) | data, weights, GPU |

The exact command behind each file in `results/` is in `results/MANIFEST.md`.
