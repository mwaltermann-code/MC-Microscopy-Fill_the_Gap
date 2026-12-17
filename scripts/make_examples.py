"""Write the example arrays behind figures F1 (data and masks) and F2 (reconstructions).

This is the only figure input that needs the models; ``scripts/make_figures.py`` then reads
``results/`` alone. Everything comes from one benchmark v2 test image:

- F1: the clean image; the benchmark masks of the three patterns at ``--percent``; three
  training masks of each model, drawn with the training code (U-Net:
  ``TargetCoverageSampler`` with the ``data.target_masks`` section of the frozen config,
  seeds 0-2; diffusion: ``controlled_mask`` at 60-90 %, seeds 0-2).
- F2: the damaged image of ``--pattern`` at ``--percent`` and both models' mean and
  calibrated std: U-Net (released weights, scale from ``results/benchmark/
  unet_calibration.json``), EDM (released weights, 32 samples, 24 steps, sigma_max 5,
  rho 7, bf16, first seed 20000 as in the teammate's evaluation; scale from
  ``results/benchmark/edm_calibration.json``). Arrays in normalised units (raw / 65535).

Output: ``results/examples/examples.npz`` and ``examples.json`` (settings and the masked
PSNR of each model on this image). EDM sampling in bf16 is not bit-reproducible across GPUs.

Run from the repository root (GPU recommended; about 15 s on an RTX 3090):

    python -m scripts.make_examples
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data.data_pipeline import ManifestInpaintingDataset
from data.mask_sampler import TargetCoverageSampler
from models.diffusion.controlled import controlled_mask
from models.diffusion.scan_predictor import EDMPredictor
from scanning.inference import UNetPredictor
from training.config import load_config

BENCHMARK = Path("benchmark/dataset/phase1_v2/scarred/test/manifest.csv")
UNET_RUN = Path("weights/unet_w64_2080")
EDM_WEIGHTS = Path("weights/edm_w64_mask60_90/best.pt")
EDM_SETTINGS = {"samples": 32, "steps": 24, "sigma_max": 5.0, "rho": 7.0, "seed": 20000}
PATTERNS = ("regular_rows", "random_rows", "pixel_runs")


def masked_psnr(mean: np.ndarray, target: np.ndarray, missing: np.ndarray) -> float:
    """PSNR on the missing pixels (data range 1)."""
    mse = float(np.mean((mean[missing] - target[missing]) ** 2))
    return 10.0 * np.log10(1.0 / mse)


def scale(path: Path) -> float:
    """Calibration scale from a JSON file with a ``scale`` key."""
    return float(json.loads(path.read_text())["scale"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", default="026.gwy (2).tiff", help="test source name")
    parser.add_argument("--pattern", default="random_rows", choices=PATTERNS)
    parser.add_argument("--percent", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path("results/examples"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    device = torch.device(args.device)

    dataset = ManifestInpaintingDataset(BENCHMARK)
    with BENCHMARK.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {r["sample_id"]: i for i, r in enumerate(rows)}

    def sample(pattern: str) -> dict[str, torch.Tensor]:
        key = f"{args.image}__{pattern}__p{args.percent:03d}__v00"
        return dataset[index[key]]

    arrays: dict[str, np.ndarray] = {}
    for pattern in PATTERNS:
        arrays[f"bench_mask_{pattern}"] = (
            sample(pattern)["missing_mask"][0].numpy() > 0.5
        )
    chosen = sample(args.pattern)
    target = chosen["target"][0].numpy()
    damaged = chosen["damaged"][0].numpy()
    missing = chosen["missing_mask"][0].numpy() > 0.5
    arrays.update(clean=target, damaged=damaged, missing=missing)

    shape = target.shape
    config = load_config(UNET_RUN / "config.yaml")
    sampler = TargetCoverageSampler.from_config(config["data"]["target_masks"])
    unet_specs = []
    for seed in range(3):
        draw = sampler.sample(shape, seed)
        arrays[f"unet_train_mask_{seed}"] = draw.mask
        unet_specs.append(
            {"coverage": draw.coverage, "methods": [m for m, _ in draw.specs]}
        )
    edm_specs = []
    for seed in range(3):
        label, mask = controlled_mask(seed, 0.6, 0.9)
        arrays[f"edm_train_mask_{seed}"] = np.asarray(mask, dtype=bool)
        edm_specs.append({"coverage": float(np.mean(mask)), "methods": [label]})

    x = torch.from_numpy(np.stack([damaged * ~missing, (~missing).astype(np.float32)]))
    x = x[None].float().to(device)
    report: dict[str, dict] = {}
    unet = UNetPredictor(UNET_RUN, "last", device)
    edm = EDMPredictor(device, EDM_WEIGHTS, precision="bf16", **EDM_SETTINGS)
    scales = {
        "unet": scale(Path("results/benchmark/unet_calibration.json")),
        "edm": scale(Path("results/benchmark/edm_calibration.json")),
    }
    for name, predictor in (("unet", unet), ("edm", edm)):
        with torch.inference_mode():
            mean, std = predictor.predict(x)
        mean = mean[0].float().cpu().numpy()
        mean = np.where(missing, np.clip(mean, 0.0, 1.0), damaged)
        std = np.where(missing, std[0].float().cpu().numpy() * scales[name], 0.0)
        arrays[f"{name}_mean"], arrays[f"{name}_std"] = mean, std
        inside = np.abs(mean - target)[missing] <= 1.645 * std[missing]
        report[name] = {
            "masked_psnr_db": masked_psnr(mean, target, missing),
            "coverage_90": float(np.mean(inside)),
            "std_scale": scales[name],
        }

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "examples.npz",
        **{
            k: v.astype(np.float32) if v.dtype.kind == "f" else v
            for k, v in arrays.items()
        },
    )
    meta = {
        "image": args.image,
        "pattern": args.pattern,
        "percent": args.percent,
        "benchmark_manifest": str(BENCHMARK),
        "unet_weights": str(UNET_RUN / "checkpoints/last.pt"),
        "edm_weights": str(EDM_WEIGHTS),
        "edm_settings": EDM_SETTINGS | {"precision": "bf16"},
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "unet_train_masks": unet_specs,
        "edm_train_masks": edm_specs,
        "models": report,
    }
    (args.out / "examples.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
