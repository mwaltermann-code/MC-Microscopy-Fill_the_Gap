"""Entry point: predict, calibrate, write reconstructions and score a trained model.

Each evaluation is its own run directory ``<runs-dir>/YYYY-MM-DD_HHMMSS_eval_<slug>/`` that
points to the training run in ``meta.json``; the training run is not changed.

Steps:

1. Load ``checkpoints/<checkpoint>.pt`` and ``config.yaml`` of the training run. Per image:
   in ``prob`` mode ``eval.samples`` prior samples; the *mean* output is the average of the
   sample means, its variance = variance of the sample means + mean predicted variance. The
   *sample* output (``prob`` only) is the first single sample with its own predicted std.
   ``gaussian`` mode has the mean output with the predicted std; ``mean`` mode no std.
2. Calibration on val: ``s = quantile_level(|error| / std) / z_level`` over all missing pixels
   of val, separately per output (``calibration.json``). Fitted on val even when another
   split is evaluated; the test split is for final models only. The Gaussian z is used for
   every ``loss.likelihood``, because the challenge scores ``coverage_90`` as |error| within
   1.645 x std; for a Laplace model the fitted scale absorbs the ~1 % difference (1.628).
3. Measured pixels are pasted back with their exact raw values; std is 0 there. Written as
   float32 .tif in raw units (0..65535) under the scarred image's file stem:
   ``recon_mean/``, ``std_mean/``, ``recon_sample/``, ``std_sample/`` (std calibrated).
4. Scores per image with ``evaluate.compute_metrics`` (same code as the team's CLI) to
   ``scores_<output>.csv``, with damage types and coverage from the manifest; pooled numbers
   in ``summary.json``. The official CLI can be run on the same folders.
5. Figures (.jpg) in ``figures/``.

Usage::

    python -m evaluation.predict --run runs/<training run> --split val

``--split`` may also name an extra fixed set under ``dataset/scarred/`` (e.g. ``val_areas``,
other masks on the val images); its std is calibrated on val like the test split.
``summary.json`` also holds ``by_damage_type``: the per-image means for the images whose mask
contains each damage type (an image with several types counts for each).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

from evaluation.plots import (
    save_calibration,
    save_mse_vs_coverage,
    save_panel,
    save_profiles,
    save_spectra,
)
from models.prob_unet import ProbUNet
from training.config import load_config, resolve_path
from training.data import build_dataset, build_loader
from training.run_dir import collect_meta, create_run_dir, write_run_files
from training.train import autocast, set_backends, to_device

# isort: split
# data_pipeline and evaluate live in src/, which the training package puts on sys.path.
from data_pipeline import UINT16_SCALE, _read_grayscale, _resolve_source
from evaluate import compute_metrics

# Run directory names start with "YYYY-MM-DD_HHMMSS_".
_STAMP_LENGTH = len("YYYY-MM-DD_HHMMSS_")
# Single samples kept per image for the figures.
_PLOT_SAMPLES = 2
# Per-image metrics averaged into summary.json.
_SUMMARY_KEYS = (
    "MSE", "PSNR", "SSIM", "Pearson", "MAE", "gradient_Pearson", "distribution_distance",
    "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90",
)  # fmt: skip


@dataclass
class Predictions:
    """Predictions for a split, in normalised units, ``[N, H, W]`` unless noted.

    Attributes
    ----------
    mean, std : np.ndarray
        Mean output and its unscaled total std (None in ``mean`` mode).
    sample, sample_std : np.ndarray or None
        First single sample and its own predicted std (``prob`` mode only).
    samples : np.ndarray or None
        ``[S, N, H, W]`` single samples for the figures (``prob`` mode only).
    target, missing : np.ndarray
        Clean image and missing mask (1 = missing).
    indices : list of int
        Manifest row of each image.
    """

    mean: np.ndarray
    std: np.ndarray | None
    sample: np.ndarray | None
    sample_std: np.ndarray | None
    samples: np.ndarray | None
    target: np.ndarray
    missing: np.ndarray
    indices: list[int]


def combine_samples(
    means: torch.Tensor, logvars: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean output and total std of K samples (see the module docstring, step 1).

    Parameters
    ----------
    means, logvars : torch.Tensor
        ``[K, B, 1, H, W]`` as returned by ``ProbUNet.sample``; ``logvars`` None in ``mean``
        mode.

    Returns
    -------
    mean : torch.Tensor
        ``[B, H, W]``, average of the sample means.
    std : torch.Tensor or None
        ``[B, H, W]``, sqrt(mean predicted variance + variance of the sample means); unscaled.
    """
    mean = means.mean(dim=0)[:, 0]
    if logvars is None:
        return mean, None
    total = torch.exp(logvars).mean(dim=0) + means.var(dim=0, unbiased=False)
    return mean, total.sqrt()[:, 0]


@torch.no_grad()
def predict_mean_std(
    model: ProbUNet,
    x: torch.Tensor,
    n_samples: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean output and unscaled total std for one batch of inputs.

    Parameters
    ----------
    model : ProbUNet
        Trained model, in eval mode.
    x : torch.Tensor
        Input ``[B, 2, H, W]`` (damaged image, observed mask).
    n_samples : int
        Number of prior samples K (``prob`` mode; the other modes use 1).
    generator : torch.Generator, optional
        Random generator for the latent samples, on the device of ``x``.

    Returns
    -------
    mean, std : torch.Tensor
        ``[B, H, W]``; ``std`` None in ``mean`` mode. See ``combine_samples``.
    """
    return combine_samples(*model.sample(x, n_samples, generator))


@torch.no_grad()
def predict(
    model: ProbUNet,
    dataset: torch.utils.data.Dataset,
    config: dict[str, Any],
    device: torch.device,
    max_batches: int | None,
) -> Predictions:
    """Predict every image of a manifest dataset (see the module docstring, step 1).

    Parameters
    ----------
    model : ProbUNet
        Trained model.
    dataset : ManifestInpaintingDataset
        Split to predict.
    config : dict
        Resolved config of the training run (uses ``seed``, ``eval``, ``data``, ``optim``).
    device : torch.device
        Device.
    max_batches : int, optional
        Predict only this many batches (smoke tests).

    Returns
    -------
    Predictions
        Arrays on the CPU.
    """
    prob = config["model"]["mode"] == "prob"
    n_samples = int(config["eval"]["samples"]) if prob else 1
    loader = build_loader(config, dataset, shuffle=False)
    generator = torch.Generator(device=device).manual_seed(int(config["seed"]))
    model.eval()
    parts: dict[str, list[np.ndarray]] = {}

    def keep(key: str, value: torch.Tensor | None) -> None:
        if value is not None:
            parts.setdefault(key, []).append(value.float().cpu().numpy())

    seen = 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        x, target, missing = to_device(
            batch, device, bool(config["optim"]["channels_last"])
        )
        with autocast(device, bool(config["optim"]["bf16"])):
            means, logvars = model.sample(x, n_samples, generator)
        mean, std = combine_samples(means, logvars)
        keep("mean", mean)
        keep("std", std)
        if prob:
            keep("sample", means[0, :, 0])
            keep("sample_std", torch.exp(0.5 * logvars[0, :, 0]))
            keep("samples", means[:_PLOT_SAMPLES, :, 0])
        keep("target", target[:, 0])
        keep("missing", missing[:, 0])
        seen += x.shape[0]
    if seen == 0:
        raise ValueError("no images predicted")

    def joined(key: str, axis: int = 0) -> np.ndarray | None:
        return np.concatenate(parts[key], axis=axis) if key in parts else None

    return Predictions(
        mean=joined("mean"),
        std=joined("std"),
        sample=joined("sample"),
        sample_std=joined("sample_std"),
        samples=joined("samples", axis=1),
        target=joined("target"),
        missing=joined("missing"),
        indices=list(range(seen)),
    )


def missing_errors(
    prediction: np.ndarray, std: np.ndarray, target: np.ndarray, missing: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """|error| and std over all missing pixels, as flat arrays.

    The prediction is clipped to [0, 1] first, as in the written files.
    """
    sel = missing > 0.5
    abs_err = np.abs(np.clip(prediction, 0.0, 1.0) - target)[sel]
    return abs_err.astype(np.float64), std[sel].astype(np.float64)


def pooled_masked_mse(
    prediction: np.ndarray, target: np.ndarray, missing: np.ndarray
) -> float:
    """MSE over all missing pixels of a split (prediction clipped to [0, 1])."""
    sel = missing > 0.5
    return float(
        np.mean((np.clip(prediction, 0.0, 1.0) - target)[sel].astype(np.float64) ** 2)
    )


def z_value(level: float) -> float:
    """Half-width of the central ``level`` interval of a standard normal (0.9 -> 1.645)."""
    return statistics.NormalDist().inv_cdf(0.5 + level / 2)


def fit_scale(abs_err: np.ndarray, std: np.ndarray, level: float) -> float:
    """Scale factor for the std so that a share ``level`` of errors lies within z * s * std.

    Parameters
    ----------
    abs_err, std : np.ndarray
        |error| and predicted std per pixel (flat, std > 0).
    level : float
        Nominal level, e.g. 0.9.

    Returns
    -------
    float
        ``s = quantile_level(|error| / std) / z_level``.

    Raises
    ------
    ValueError
        If the inputs are empty or a std is not positive.
    """
    if abs_err.size == 0:
        raise ValueError("no pixels to fit the calibration on")
    if np.any(std <= 0):
        raise ValueError("std must be positive for calibration")
    return float(np.quantile(abs_err / std, level) / z_value(level))


def coverage(
    abs_err: np.ndarray, std: np.ndarray, level: float, scale: float = 1.0
) -> float:
    """Share of pixels with |error| <= z_level * scale * std."""
    return float(np.mean(abs_err <= z_value(level) * scale * std))


def to_raw(
    prediction: np.ndarray,
    std: np.ndarray | None,
    damaged_raw: np.ndarray,
    missing: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reconstruction and calibrated std of one image in raw units, measured pixels pasted.

    Parameters
    ----------
    prediction : np.ndarray
        ``[H, W]`` normalised prediction; clipped to [0, 1].
    std : np.ndarray, optional
        ``[H, W]`` unscaled std (normalised units).
    damaged_raw : np.ndarray
        ``[H, W]`` uint16 scarred image; its measured pixels are the exact raw values.
    missing : np.ndarray
        ``[H, W]`` mask, 1 = missing.
    scale : float
        Calibration factor for the std.

    Returns
    -------
    recon, std_raw : np.ndarray
        float32 ``[H, W]`` in 0..65535; ``std_raw`` is 0 on measured pixels (None without std).
    """
    sel = missing > 0.5
    recon = np.where(sel, np.clip(prediction, 0.0, 1.0) * UINT16_SCALE, damaged_raw)
    std_raw = None if std is None else np.where(sel, scale * std * UINT16_SCALE, 0.0)
    return recon.astype(np.float32), (
        None if std_raw is None else std_raw.astype(np.float32)
    )


def load_model(
    run: Path, checkpoint: str, device: torch.device
) -> tuple[ProbUNet, int]:
    """Load a trained model; returns it with the epoch of the checkpoint.

    Raises
    ------
    FileNotFoundError
        If the checkpoint does not exist.
    """
    path = run / "checkpoints" / f"{checkpoint}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    model = ProbUNet.from_config(payload["config"]["model"]).to(device)
    model.load_state_dict(payload["model"])
    return model, int(payload["epoch"])


def write_and_score(
    eval_dir: Path,
    dataset: Any,
    preds: Predictions,
    output: str,
    prediction: np.ndarray,
    std: np.ndarray | None,
    scale: float,
) -> list[dict[str, Any]]:
    """Write the files of one output and score each image with ``compute_metrics``.

    Parameters
    ----------
    eval_dir : Path
        Evaluation run directory.
    dataset : ManifestInpaintingDataset
        The split (for the manifest rows and raw files).
    preds : Predictions
        Predictions of the split.
    output : {"mean", "sample"}
        Output name; files go to ``recon_<output>/`` and ``std_<output>/``.
    prediction, std : np.ndarray
        ``[N, H, W]`` prediction and unscaled std (std may be None).
    scale : float
        Calibration factor.

    Returns
    -------
    list of dict
        One score row per image.
    """
    recon_dir = eval_dir / f"recon_{output}"
    recon_dir.mkdir()
    std_dir = None
    if std is not None:
        std_dir = eval_dir / f"std_{output}"
        std_dir.mkdir()
    rows = []
    for n, index in enumerate(preds.indices):
        row = dataset.rows[index]
        stem = Path(row["output"]).stem
        damaged_raw = _read_grayscale(dataset.manifest_dir / row["output"])
        truth_raw = _read_grayscale(
            _resolve_source(row["source"], dataset.manifest_dir)
        )
        recon, std_raw = to_raw(
            prediction[n],
            None if std is None else std[n],
            damaged_raw,
            preds.missing[n],
            scale,
        )
        tifffile.imwrite(recon_dir / f"{stem}.tif", recon, photometric="minisblack")
        if std_dir is not None:
            tifffile.imwrite(std_dir / f"{stem}.tif", std_raw, photometric="minisblack")
        metrics = compute_metrics(truth_raw, recon, preds.missing[n] > 0.5, std_raw)
        metadata = dataset[index]["metadata"]
        rows.append(
            {
                "image": stem,
                "source": metadata["source"],
                "damage_types": metadata["damage_types"],
                "coverage": metadata["coverage"],
                "seed": metadata["seed"],
                **metrics,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write score rows to a CSV file."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean over images of the main per-image metrics (finite values only)."""
    summary = {}
    for key in _SUMMARY_KEYS:
        values = np.array([r[key] for r in rows if key in r], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            summary[f"mean_{key}"] = float(values.mean())
    return summary


def summarise_by_damage_type(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """:func:`summarise` per damage type, over the images whose mask contains that type.

    Parameters
    ----------
    rows : list of dict
        Per-image scores with ``damage_types`` (names joined by ``+``).

    Returns
    -------
    dict
        ``{type: {"n_images": n, "mean_<metric>": value, ...}}``, types sorted by name.
    """
    types = sorted({t for r in rows for t in str(r["damage_types"]).split("+") if t})
    result = {}
    for name in types:
        chosen = [r for r in rows if name in str(r["damage_types"]).split("+")]
        result[name] = {"n_images": len(chosen), **summarise(chosen)}
    return result


def pick_profiles(
    preds: Predictions, order: np.ndarray, n_profiles: int = 3
) -> list[tuple[int, int, str]]:
    """Choose images near the median rank that have a fully missing row; that row is drawn.

    Returns
    -------
    list of (image index, row, title)
        Up to ``n_profiles`` picks; fewer if not enough images have a fully missing row.
    """
    median = len(order) // 2
    by_distance = sorted(range(len(order)), key=lambda r: abs(r - median))
    picks = []
    height = preds.missing.shape[1]
    for rank in by_distance:
        image = int(order[rank])
        full_rows = np.flatnonzero(preds.missing[image].min(axis=1) > 0.5)
        if full_rows.size:
            row = int(full_rows[np.argmin(np.abs(full_rows - height // 2))])
            picks.append((image, row, f"rank {rank + 1}/{len(order)} by masked MSE"))
        if len(picks) == n_profiles:
            break
    return picks


def make_figures(
    figures: Path,
    preds: Predictions,
    dataset: Any,
    scores: list[dict[str, Any]],
    scales: dict[str, float],
    errors: dict[str, tuple[np.ndarray, np.ndarray]],
    level: float,
) -> None:
    """Write the evaluation figures (gallery, profiles, calibration, MSE, spectra)."""
    mse = np.array([r["MSE"] for r in scores]) / UINT16_SCALE**2
    order = np.argsort(mse)
    picks = {"best": order[0], "median": order[len(order) // 2], "worst": order[-1]}
    chosen = [int(i) for i in picks.values()]
    std_mean = None if preds.std is None else scales["mean"] * preds.std
    damaged = np.stack(
        [dataset[preds.indices[i]]["damaged"][0].numpy() for i in chosen]
    )
    save_panel(
        figures / "gallery.jpg",
        damaged=damaged,
        target=preds.target[chosen],
        missing=preds.missing[chosen],
        mean=np.clip(preds.mean[chosen], 0.0, 1.0),
        samples=None if preds.samples is None else preds.samples[:, chosen],
        std=None if std_mean is None else std_mean[chosen] * preds.missing[chosen],
        row_titles=[
            f"{name}: {scores[i]['damage_types']}\n"
            f"{100 * scores[i]['coverage']:.0f} % missing, MSE {mse[i]:.2e}"
            for name, i in zip(picks, chosen, strict=True)
        ],
    )
    profiles = pick_profiles(preds, order)
    if profiles:
        save_profiles(
            figures / "profiles.jpg",
            preds.target, preds.missing, preds.mean, std_mean, preds.samples, profiles, level,
        )  # fmt: skip
    else:
        print("no image with a fully missing row: profiles.jpg skipped", flush=True)
    if errors:
        save_calibration(
            figures / "calibration.jpg",
            {name: (*errors[name], scales[name]) for name in errors},
        )
    save_mse_vs_coverage(
        figures / "mse_vs_coverage.jpg",
        np.array([r["coverage"] for r in scores]),
        mse,
        [r["damage_types"] for r in scores],
    )
    pasted = {"truth": preds.target}
    for name, prediction in (("mean", preds.mean), ("single sample", preds.sample)):
        if prediction is not None:
            pasted[name] = np.where(
                preds.missing > 0.5, np.clip(prediction, 0.0, 1.0), preds.target
            )
    save_spectra(figures / "spectra.jpg", pasted)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments; see the module docstring."""
    parser = argparse.ArgumentParser(description="Evaluate a trained inpainting model.")
    parser.add_argument("--run", required=True, help="training run directory")
    parser.add_argument(
        "--split",
        default="val",
        help="val, test or an extra fixed set under dataset/scarred/ (e.g. val_areas)",
    )
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--slug", default=None, help="default: <training slug>_<split>")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--runs-dir", default="runs", help="parent of the evaluation run"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-batches", type=int, default=None, help="smoke tests only"
    )
    args = parser.parse_args(argv)
    if args.split == "train":
        parser.error("--split train is not a fixed set; use val, test or an extra set")
    return args


def main(argv: list[str] | None = None) -> Path:
    """Evaluate a training run; returns the evaluation run directory.

    Raises
    ------
    RuntimeError
        If CUDA is requested but not available.
    """
    args = parse_args(argv)
    run = resolve_path(args.run)
    config = load_config(run / "config.yaml", args.set)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but not available; pass --device cpu to run on CPU"
        )
    set_backends(config["optim"])
    model, epoch = load_model(run, args.checkpoint, device)
    if config["optim"]["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    mode = config["model"]["mode"]
    level = float(config["eval"]["calibration_level"])

    slug = args.slug or f"{run.name[_STAMP_LENGTH:]}_{args.split}"
    eval_dir = create_run_dir(resolve_path(args.runs_dir), f"eval_{slug}")
    figures = eval_dir / "figures"
    figures.mkdir()
    extra = {
        "training_run": str(run),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": epoch,
        "split": args.split,
        "max_batches": args.max_batches,
    }
    write_run_files(eval_dir, config, collect_meta(int(config["seed"]), extra))
    print(f"evaluation directory: {eval_dir}", flush=True)

    dataset = build_dataset(config, args.split)
    preds = predict(model, dataset, config, device, args.max_batches)
    val_preds = preds
    if args.split != "val":
        val_preds = predict(
            model, build_dataset(config, "val"), config, device, args.max_batches
        )

    outputs = {"mean": (preds.mean, preds.std, val_preds.mean, val_preds.std)}
    if mode == "prob":
        outputs["sample"] = (
            preds.sample,
            preds.sample_std,
            val_preds.sample,
            val_preds.sample_std,
        )
    scales: dict[str, float] = {}
    scores: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    calibration: dict[str, Any] = {"level": level, "fitted_on": "val", "scales": {}}
    summary: dict[str, Any] = {
        "mode": mode,
        "split": args.split,
        "n_images": len(preds.indices),
    }
    if mode == "prob":
        summary["samples"] = int(config["eval"]["samples"])
    for name, (prediction, std, val_prediction, val_std) in outputs.items():
        scale = 1.0
        entry: dict[str, Any] = {}
        if std is not None:
            scale = fit_scale(*missing_errors(val_prediction, val_std, val_preds.target,
                                              val_preds.missing), level)  # fmt: skip
            calibration["scales"][name] = scale
            errors[name] = missing_errors(prediction, std, preds.target, preds.missing)
            entry["coverage_unscaled"] = coverage(*errors[name], level)
            entry["coverage_calibrated"] = coverage(*errors[name], level, scale)
            entry["scale"] = scale
        scales[name] = scale
        entry["pooled_masked_mse"] = pooled_masked_mse(
            prediction, preds.target, preds.missing
        )
        rows = write_and_score(eval_dir, dataset, preds, name, prediction, std, scale)
        write_csv(eval_dir / f"scores_{name}.csv", rows)
        entry.update(summarise(rows))
        summary[name] = entry
        scores[name] = rows
        print(
            f"{name}: " + " ".join(f"{k}={v:.4g}" for k, v in entry.items()), flush=True
        )
        entry["by_damage_type"] = summarise_by_damage_type(rows)
    (eval_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    make_figures(figures, preds, dataset, scores["mean"], scales, errors, level)
    print(f"done; outputs in {eval_dir}", flush=True)
    return eval_dir


if __name__ == "__main__":
    main()
