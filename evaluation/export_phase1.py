"""Entry point: export a trained model's predictions in the team's Phase 1 benchmark format.

The Phase 1 benchmark (``phase1_v2``: 52 scans per split x 3 mask patterns x 10-90 % missing
in 10 % steps; ``phase1_v1`` had 20/40/60/90 %) is scored by the team's ``evaluate_phase1``. It expects, per manifest row, one uint16
TIFF named after the full output stem, with the measured pixels unchanged, and optionally a
float32 std map in raw intensity units (0..65535) as ``.npy`` under the same stem.

Steps:

1. Load ``checkpoints/<checkpoint>.pt`` and ``config.yaml`` of the training run and predict
   every image of the benchmark's ``validation`` split, and of ``test`` if requested, with
   :func:`evaluation.predict.predict` (inputs from the damaged image and mask only).
2. Quantise: ``rint(65535 * clip(mean, 0, 1))`` on missing pixels, exact raw values on measured
   pixels.
3. Calibration as fixed by the benchmark for every model: one factor
   ``s = quantile_level(|error| / max(std, std_floor)) / z_level``, pooled over all missing
   pixels of the benchmark's *validation* split, with the error of the quantised
   reconstruction. The same factor is used for test.
4. Write into a new run directory ``<runs-dir>/YYYY-MM-DD_HHMMSS_phase1_<slug>_<split>/``:
   ``reconstructions/<stem>.tiff``, ``uncertainty/<stem>.npy`` (calibrated std),
   ``uncertainty_raw/<stem>.npy`` (unscaled std), ``calibration.json``, ``meta.json`` and
   ``config.yaml``. The std is 0 on measured pixels. The test targets are never read for the
   export; only the validation targets enter, through the calibration.

Usage (from the repository root)::

    python -m evaluation.export_phase1 --run runs/<training run> \\
        --benchmark phase1_team_v2/dataset/phase1_v2 --split validation --checkpoint last

Scoring is then done with the team's tools from the benchmark bundle root (``phase1_team_v2/``,
two levels above ``--benchmark``; the command is printed).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

from evaluation.predict import (
    _STAMP_LENGTH,
    Predictions,
    fit_scale,
    load_model,
    predict,
)
from training.config import load_config, resolve_path
from training.run_dir import collect_meta, create_run_dir, write_run_files
from training.train import set_backends

# isort: split
# data_pipeline lives in src/, which the training package puts on sys.path.
from data_pipeline import UINT16_SCALE, ManifestInpaintingDataset, _read_grayscale

SPLITS = ("validation", "test")
# Level and std floor of the benchmark's calibration (PHASE1_BENCHMARK.md, EDM section).
CALIBRATION_LEVEL = 0.9
STD_FLOOR = 1e-6


def benchmark_dataset(benchmark: Path, split: str) -> ManifestInpaintingDataset:
    """The fixed dataset of one benchmark split.

    Parameters
    ----------
    benchmark : Path
        Benchmark root (``.../phase1_v2``) with ``scarred/<split>/manifest.csv``.
    split : {"validation", "test"}
        Split name as used by the benchmark.

    Returns
    -------
    ManifestInpaintingDataset
        Dataset in manifest order.

    Raises
    ------
    ValueError
        If the split is unknown or its manifest is missing.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    manifest = benchmark / "scarred" / split / "manifest.csv"
    if not manifest.is_file():
        raise ValueError(f"benchmark manifest not found: {manifest}")
    return ManifestInpaintingDataset(manifest)


def quantise(
    prediction: np.ndarray, damaged_raw: np.ndarray, missing: np.ndarray
) -> np.ndarray:
    """uint16 reconstruction: rounded prediction on missing pixels, raw values elsewhere.

    Parameters
    ----------
    prediction : np.ndarray
        ``[H, W]`` normalised prediction; clipped to [0, 1].
    damaged_raw : np.ndarray
        ``[H, W]`` uint16 damaged image; its measured pixels are kept exactly.
    missing : np.ndarray
        ``[H, W]`` mask, 1 = missing.

    Returns
    -------
    np.ndarray
        ``[H, W]`` uint16 reconstruction.
    """
    filled = np.rint(UINT16_SCALE * np.clip(prediction, 0.0, 1.0)).astype(np.uint16)
    return np.where(missing > 0.5, filled, damaged_raw).astype(np.uint16)


def raw_images(dataset: ManifestInpaintingDataset) -> list[np.ndarray]:
    """The uint16 damaged images of a dataset, in manifest order."""
    return [
        _read_grayscale(dataset.manifest_dir / row["output"]) for row in dataset.rows
    ]


def benchmark_scale(
    preds: Predictions, damaged_raw: list[np.ndarray], level: float, floor: float
) -> float:
    """Calibration factor of the benchmark, fitted on one split (its validation split).

    Parameters
    ----------
    preds : Predictions
        Predictions with ``std`` and ``target`` (normalised units).
    damaged_raw : list of np.ndarray
        uint16 damaged images in the order of ``preds``.
    level : float
        Nominal level, e.g. 0.9.
    floor : float
        Lower bound applied to the std (normalised units).

    Returns
    -------
    float
        ``quantile_level(|error| / max(std, floor)) / z_level`` over all missing pixels, with
        the error of the quantised reconstruction.

    Raises
    ------
    ValueError
        If the predictions have no std.
    """
    if preds.std is None:
        raise ValueError("the model has no std output; use a gaussian or prob model")
    errors, stds = [], []
    for n, damaged in enumerate(damaged_raw):
        sel = preds.missing[n] > 0.5
        recon = quantise(preds.mean[n], damaged, preds.missing[n]) / UINT16_SCALE
        errors.append(np.abs(recon - preds.target[n])[sel])
        stds.append(np.maximum(preds.std[n][sel], floor))
    abs_err = np.concatenate(errors).astype(np.float64)
    std = np.concatenate(stds).astype(np.float64)
    return fit_scale(abs_err, std, level)


def std_map(std: np.ndarray, missing: np.ndarray, scale: float) -> np.ndarray:
    """float32 std in raw units on missing pixels, 0 on measured pixels."""
    return np.where(missing > 0.5, scale * std * UINT16_SCALE, 0.0).astype(np.float32)


def write_split(
    out_dir: Path,
    dataset: ManifestInpaintingDataset,
    preds: Predictions,
    damaged_raw: list[np.ndarray],
    scale: float,
) -> int:
    """Write reconstructions and calibrated and unscaled std maps of one split.

    Parameters
    ----------
    out_dir : Path
        Run directory; ``reconstructions/``, ``uncertainty/`` and ``uncertainty_raw/`` are
        created in it.
    dataset : ManifestInpaintingDataset
        The split (for the output stems).
    preds : Predictions
        Predictions in manifest order; must have ``std``.
    damaged_raw : list of np.ndarray
        uint16 damaged images in manifest order.
    scale : float
        Calibration factor.

    Returns
    -------
    int
        Number of images written.

    Raises
    ------
    ValueError
        If the number of predictions does not match the manifest.
    """
    if len(preds.indices) != len(dataset.rows):
        raise ValueError(
            f"{len(preds.indices)} predictions for {len(dataset.rows)} manifest rows"
        )
    folders = {}
    for name in ("reconstructions", "uncertainty", "uncertainty_raw"):
        folders[name] = out_dir / name
        folders[name].mkdir()
    for n, row in enumerate(dataset.rows):
        stem = Path(row["output"]).stem
        missing = preds.missing[n]
        tifffile.imwrite(
            folders["reconstructions"] / f"{stem}.tiff",
            quantise(preds.mean[n], damaged_raw[n], missing),
        )
        np.save(
            folders["uncertainty"] / f"{stem}.npy",
            std_map(preds.std[n], missing, scale),
        )
        np.save(
            folders["uncertainty_raw"] / f"{stem}.npy",
            std_map(preds.std[n], missing, 1.0),
        )
    return len(dataset.rows)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments; see the module docstring."""
    parser = argparse.ArgumentParser(
        description="Export predictions in the Phase 1 benchmark format."
    )
    parser.add_argument("--run", required=True, help="training run directory")
    parser.add_argument(
        "--benchmark", required=True, help="benchmark root, e.g. .../dataset/phase1_v2"
    )
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--slug", default=None, help="default: <training slug>")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--runs-dir", default="runs", help="parent of the export run")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Export one benchmark split; returns the export run directory.

    Raises
    ------
    RuntimeError
        If CUDA is requested but not available.
    """
    args = parse_args(argv)
    run = resolve_path(args.run)
    benchmark = resolve_path(args.benchmark)
    config = load_config(run / "config.yaml", args.set)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; pass --device cpu")
    set_backends(config["optim"])
    model, epoch = load_model(run, args.checkpoint, device)
    if config["optim"]["channels_last"]:
        model = model.to(memory_format=torch.channels_last)

    slug = args.slug or run.name[_STAMP_LENGTH:]
    out_dir = create_run_dir(resolve_path(args.runs_dir), f"phase1_{slug}_{args.split}")
    meta_extra = {
        "training_run": str(run),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": epoch,
        "benchmark": str(benchmark),
        "split": args.split,
    }
    write_run_files(out_dir, config, collect_meta(int(config["seed"]), meta_extra))
    print(f"export directory: {out_dir}", flush=True)

    val_set = benchmark_dataset(benchmark, "validation")
    val_preds = predict(model, val_set, config, device, None)
    val_raw = raw_images(val_set)
    scale = benchmark_scale(val_preds, val_raw, CALIBRATION_LEVEL, STD_FLOOR)
    if args.split == "validation":
        dataset, preds, damaged_raw = val_set, val_preds, val_raw
    else:
        dataset = benchmark_dataset(benchmark, args.split)
        preds = predict(model, dataset, config, device, None)
        damaged_raw = raw_images(dataset)
    count = write_split(out_dir, dataset, preds, damaged_raw, scale)
    calibration: dict[str, Any] = {
        "level": CALIBRATION_LEVEL,
        "z": statistics.NormalDist().inv_cdf(0.5 + CALIBRATION_LEVEL / 2),
        "std_floor": STD_FLOOR,
        "fitted_on": "validation",
        "scale": scale,
    }
    (out_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    print(f"wrote {count} images; calibration scale {scale:.4g}", flush=True)
    print(
        f"score from {benchmark.parent.parent}/:\n"
        f"  python -m src.evaluate_phase1 --dataset {benchmark} --split {args.split}"
        f" --recon {out_dir / 'reconstructions'}"
        f" --uncertainty {out_dir / 'uncertainty'}"
        f" --raw-uncertainty {out_dir / 'uncertainty_raw'}"
        f" --model-name {slug} --output {out_dir / 'evaluation'}",
        flush=True,
    )
    return out_dir


if __name__ == "__main__":
    main()
