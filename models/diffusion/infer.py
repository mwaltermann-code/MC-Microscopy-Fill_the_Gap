"""Generate EDM reconstructions, samples, uncertainty maps, and metrics.

Calibrate on validation data first::

    python -m models.diffusion.infer --checkpoint runs/edm-width48/best.pt --split val --calibrate

Then reuse the written scale on test data::

    python -m models.diffusion.infer --checkpoint runs/edm-width48/best.pt --split test \
        --calibration-json runs/edm-width48/val/uncertainty_calibration.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.data_pipeline import ManifestInpaintingDataset, RegularRowInpaintingDataset
from evaluation.evaluate import compute_metrics
from models.diffusion.model import model_from_config

UINT16_SCALE = 65535.0
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def precision_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "float32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def to_uint16(image: torch.Tensor) -> np.ndarray:
    return (
        image.clamp(0.0, 1.0).mul(UINT16_SCALE).round().cpu().numpy().astype(np.uint16)
    )


def metadata_value(
    metadata: dict[str, Any], key: str, index: int, default: Any = ""
) -> Any:
    value = metadata.get(key, default)
    if isinstance(value, torch.Tensor):
        item = value[index]
        return item.item() if item.numel() == 1 else item.tolist()
    if isinstance(value, (list, tuple)):
        return value[index]
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset"
    )
    parser.add_argument(
        "--split",
        choices=("val", "validation", "test"),
        default="val",
        help="Folder under <dataset-root>/scarred: val for dataset/, validation for the benchmark",
    )
    parser.add_argument(
        "--retained-rows",
        type=float,
        choices=(0.25, 0.33, 0.5, 0.75),
        help="Evaluate a controlled uniformly spaced retained-row fraction",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--precision", choices=("bf16", "float16", "float32"), default="bf16"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--sigma-max", type=float, default=5.0)
    parser.add_argument("--rho", type=float, default=7.0)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit the 90%% uncertainty scale; valid only on validation",
    )
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--save-individual", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Process only this many examples for a smoke run"
    )
    return parser


@torch.no_grad()
def main() -> None:
    args = build_parser().parse_args()
    if args.calibrate and args.split not in ("val", "validation"):
        raise ValueError("uncertainty calibration must use the validation split")
    if args.samples < 2:
        raise ValueError("at least two samples are required to estimate uncertainty")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if (
        args.precision == "bf16"
        and args.device.startswith("cuda")
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 was requested but this GPU does not support it")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output_name = (
        args.split
        if args.retained_rows is None
        else f"{args.split}_retain_{round(args.retained_rows * 100):02d}"
    )
    output = args.output or args.checkpoint.parent / output_name
    recon_dir = output / "reconstructions"
    uncertainty_dir = output / "uncertainty"
    samples_dir = output / "samples"
    recon_dir.mkdir(parents=True, exist_ok=True)
    uncertainty_dir.mkdir(parents=True, exist_ok=True)
    if args.save_individual:
        samples_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(
        checkpoint["ema"] if "ema" in checkpoint else checkpoint["model"]
    )
    model.eval()

    if args.retained_rows is None:
        manifest = args.dataset_root / "scarred" / args.split / "manifest.csv"
        dataset = ManifestInpaintingDataset(manifest)
    else:
        dataset = RegularRowInpaintingDataset(
            args.dataset_root / "clean" / args.split,
            retained_fraction=args.retained_rows,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    records: list[dict[str, Any]] = []
    batch_seconds = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    processed = 0
    for batch_index, batch in enumerate(tqdm(loader, desc=f"sample {args.split}")):
        damaged = batch["damaged"].to(device, non_blocking=True)
        missing = batch["missing_mask"].to(device, non_blocking=True)
        seeds = [
            args.seed + batch_index * args.samples + index
            for index in range(args.samples)
        ]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with precision_context(device, args.precision):
            generated = model.sample(
                damaged,
                missing,
                steps=args.steps,
                seeds=seeds,
                sigma_max=args.sigma_max,
                rho=args.rho,
            )
        generated = generated.float()
        mean = generated.mean(dim=0)
        std = generated.std(dim=0, unbiased=True)
        observed = 1.0 - missing
        mean = mean * missing + damaged * observed
        std = std * missing

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_seconds.append((time.perf_counter() - started) / len(damaged))
        metadata = batch["metadata"]
        for index in range(damaged.shape[0]):
            output_name = str(
                metadata_value(
                    metadata, "output", index, metadata_value(metadata, "source", index)
                )
            )
            record = {
                "stem": Path(output_name).stem,
                "mean": mean[index].cpu(),
                "std": std[index].cpu(),
                "samples": generated[:, index].cpu() if args.save_individual else None,
                "target": batch["target"][index].cpu(),
                "damaged": batch["damaged"][index].cpu(),
                "mask": batch["missing_mask"][index].cpu(),
                "damage_types": metadata_value(metadata, "damage_types", index),
                "coverage": float(metadata_value(metadata, "coverage", index, 0.0)),
                "seed": int(metadata_value(metadata, "seed", index, 0)),
            }
            records.append(record)
            processed += 1
            if args.limit is not None and processed >= args.limit:
                break
        if args.limit is not None and processed >= args.limit:
            break

    if not records:
        raise RuntimeError("no inference records were generated")

    if args.calibration_json:
        calibration = json.loads(args.calibration_json.read_text())
        uncertainty_scale = float(calibration["scale"])
    elif args.calibrate:
        ratios = []
        for record in records:
            mask = record["mask"].bool()
            error = (record["target"] - record["mean"]).abs()[mask]
            raw_std = record["std"][mask].clamp_min(1e-6)
            ratios.append((error / raw_std).numpy())
        quantile = float(np.quantile(np.concatenate(ratios), 0.90))
        uncertainty_scale = quantile / 1.645
        calibration = {
            "scale": uncertainty_scale,
            "ratio_quantile_90": quantile,
            "examples": len(records),
            "samples_per_example": args.samples,
            "steps": args.steps,
            "sigma_max": args.sigma_max,
            "checkpoint": str(args.checkpoint),
        }
        (output / "uncertainty_calibration.json").write_text(
            json.dumps(calibration, indent=2) + "\n"
        )
    else:
        uncertainty_scale = 1.0
        print(
            "warning: uncertainty is uncalibrated; pass --calibrate on val or --calibration-json"
        )

    metric_rows: list[dict[str, Any]] = []
    for record in tqdm(records, desc="write outputs"):
        stem = record["stem"]
        mask_tensor = record["mask"].bool()
        mean = record["mean"] * record["mask"] + record["damaged"] * (
            1.0 - record["mask"]
        )
        # Match the numerical floor used while fitting calibration. Otherwise
        # zero-variance clipped samples could never attain calibrated coverage.
        uncertainty = record["std"].clamp_min(1e-6) * uncertainty_scale * record["mask"]
        reconstruction_uint16 = to_uint16(mean[0])
        target_uint16 = to_uint16(record["target"][0])
        uncertainty_uint16_units = (
            uncertainty[0].numpy().astype(np.float32) * UINT16_SCALE
        )
        mask = mask_tensor[0].numpy()

        tifffile.imwrite(recon_dir / f"{stem}.tiff", reconstruction_uint16)
        raw_dir = output / "raw_uncertainty"
        raw_dir.mkdir(exist_ok=True)
        np.save(raw_dir / f"{stem}.npy", record["std"][0].numpy() * UINT16_SCALE)
        np.save(uncertainty_dir / f"{stem}.npy", uncertainty_uint16_units)
        if args.save_individual:
            for sample_index, sample in enumerate(record["samples"]):
                sample = sample * record["mask"] + record["damaged"] * (
                    1.0 - record["mask"]
                )
                tifffile.imwrite(
                    samples_dir / f"{stem}__sample{sample_index:02d}.tiff",
                    to_uint16(sample[0]),
                )

        metrics = compute_metrics(
            target_uint16,
            reconstruction_uint16,
            mask=mask,
            uncertainty=uncertainty_uint16_units,
            data_range=UINT16_SCALE,
        )
        metric_rows.append(
            {
                "name": stem,
                "damage_types": record["damage_types"],
                "coverage": record["coverage"],
                "seed": record["seed"],
                **metrics,
            }
        )

    measured = batch_seconds[1:] or batch_seconds
    runtime = {
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": args.batch_size,
        "precision": args.precision,
        "warmup_batches": int(len(batch_seconds) > 1),
        "first_batch_seconds_per_image": batch_seconds[0],
        "mean_seconds_per_image": float(np.mean(measured)),
        "median_seconds_per_image": float(np.median(measured)),
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
    }
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2))
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    numeric_keys = [
        key
        for key, value in metric_rows[0].items()
        if key not in {"name", "damage_types"}
        and isinstance(value, (int, float, np.number))
    ]
    summary = {
        "examples": len(metric_rows),
        "uncertainty_scale": uncertainty_scale,
        "checkpoint": str(args.checkpoint),
        "steps": args.steps,
        "samples": args.samples,
        "sigma_max": args.sigma_max,
        "metrics": {
            key: float(np.nanmean([float(row[key]) for row in metric_rows]))
            for key in numeric_keys
        },
    }
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    temporary.replace(output / "summary.json")
    if (output.parent / "run_summary.json").exists():
        from models.diffusion.tracking import compare

        compare(output.parent.parent)
    print(
        f"wrote {len(records)} reconstructions to {recon_dir}; "
        f"missing MSE={summary['metrics']['MSE']:.6f}, "
        f"coverage_90={summary['metrics']['coverage_90']:.4f}"
    )


if __name__ == "__main__":
    main()
