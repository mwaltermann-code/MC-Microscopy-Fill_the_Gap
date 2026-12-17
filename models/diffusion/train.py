"""Train the mask-conditioned microscopy EDM.

Example (run from the repository root):
    python -m models.diffusion.train --dataset-root dataset --output runs/edm-width48
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.data_pipeline import ManifestInpaintingDataset, make_dataloaders
from evaluation.evaluate import compute_metrics
from models.diffusion.controlled import PATTERNS
from models.diffusion.controlled import subset as validation_subset
from models.diffusion.model import EDMConfig, MicroscopyEDM
from models.diffusion.tracking import Tracker

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class ExponentialMovingAverage:
    """Device-local EMA copy used for validation and checkpoint export."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        source_parameters = dict(model.named_parameters())
        for name, parameter in self.module.named_parameters():
            parameter.lerp_(source_parameters[name].detach(), 1.0 - self.decay)
        source_buffers = dict(model.named_buffers())
        for name, buffer in self.module.named_buffers():
            buffer.copy_(source_buffers[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def precision_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "float32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def checkpoint_payload(
    model: MicroscopyEDM,
    ema: ExponentialMovingAverage,
    optimizer: torch.optim.Optimizer,
    update: int,
    epoch: int,
    best: dict[str, float],
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "model_config": model.config_dict,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": update,
        "epoch": epoch,
        "best": best,
        "arguments": vars(arguments),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def validate(
    model: MicroscopyEDM,
    loader: DataLoader,
    device: torch.device,
    precision: str,
    steps: int,
    sample_count: int,
    sigma_max: float,
    seed: int,
    limit: int | None,
    tracker: Tracker | None = None,
    update: int = 0,
) -> dict[str, float]:
    model.eval()
    missing_std = observed_std = 0.0
    observed_count = 0
    squared_error = 0.0
    missing_count = 0.0
    scores = []
    examples = 0

    progress = tqdm(loader, desc="validate", leave=False)
    for batch_index, batch in enumerate(progress):
        remaining = batch["target"].shape[0]
        if limit is not None:
            remaining = min(remaining, limit - examples)
            if remaining <= 0:
                break
        damaged = batch["damaged"][:remaining].to(device, non_blocking=True)
        target = batch["target"][:remaining].to(device, non_blocking=True)
        missing = batch["missing_mask"][:remaining].to(device, non_blocking=True)
        seeds = [
            seed + batch_index * sample_count + index for index in range(sample_count)
        ]
        with precision_context(device, precision):
            samples = model.sample(
                damaged,
                missing,
                steps=steps,
                seeds=seeds,
                sigma_max=sigma_max,
            )
        prediction = samples.float().mean(dim=0)
        squared_error += float(((prediction - target).square() * missing).sum().cpu())
        missing_count += float(missing.sum().cpu())

        prediction_cpu = prediction[:, 0].cpu().numpy()
        target_cpu = target[:, 0].cpu().numpy()
        masks = missing[:, 0].cpu().numpy().astype(bool)
        # Raw sample spread, before any inference-time calibration.
        stds = (
            samples[:, :, 0].float().std(dim=0, unbiased=sample_count > 1).cpu().numpy()
        )
        missing_std += stds[masks].sum(dtype=np.float64)
        observed_std += stds[~masks].sum(dtype=np.float64)
        observed_count += masks.size - np.count_nonzero(masks)
        for truth, recon, mask, std in zip(
            target_cpu, prediction_cpu, masks, stds, strict=True
        ):
            scores.append(
                compute_metrics(
                    truth,
                    recon,
                    mask=mask,
                    uncertainty=std if sample_count > 1 else None,
                    data_range=1.0,
                )
            )
        if batch_index == 0 and tracker is not None:
            truth, recon = target_cpu[0], prediction_cpu[0]
            tracker.preview(
                update,
                [
                    truth,
                    damaged[0, 0].cpu().numpy(),
                    recon,
                    abs(truth - recon),
                    stds[0],
                ],
            )
        examples += target.shape[0]
        if limit is not None and examples >= limit:
            break

    if not scores:
        raise ValueError("Validation requires at least one example")
    uncertainty_metrics = {}
    if sample_count > 1:
        uncertainty_metrics = {
            "mean_uncertainty_missing": float(missing_std / missing_count)
            if missing_count
            else math.nan,
            "mean_uncertainty_observed": float(observed_std / observed_count)
            if observed_count
            else math.nan,
        }
    return {
        "missing_MSE": squared_error / max(missing_count, 1.0),
        **{key: float(np.nanmean([r[key] for r in scores])) for key in scores[0]},
        **uncertainty_metrics,
        "examples": float(examples),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset"
    )
    parser.add_argument(
        "--output", type=Path, default=REPOSITORY_ROOT / "runs" / "edm-width48"
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--initialize-from", type=Path)
    parser.add_argument(
        "--mask-strategy", choices=["legacy", "controlled"], default="legacy"
    )
    parser.add_argument("--min-coverage", type=float, default=0.05)
    parser.add_argument("--max-coverage", type=float, default=0.50)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument(
        "--validation-fractions", type=int, nargs="+", help="Whole percentages"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--base-width", type=int, choices=(48, 64), default=48)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--variants-per-image", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-updates", type=int, default=30_000)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--precision", choices=("bf16", "float16", "float32"), default="bf16"
    )
    parser.add_argument("--validation-interval", type=int, default=1_000)
    parser.add_argument("--checkpoint-interval", type=int, default=1_000)
    parser.add_argument("--validation-steps", type=int, default=24)
    parser.add_argument("--validation-samples", type=int, default=4)
    parser.add_argument("--validation-sigma-max", type=float, default=5.0)
    parser.add_argument(
        "--validation-limit",
        type=int,
        help="Use only this many validation examples for quick runs",
    )
    parser.add_argument("--overfit-samples", type=int, choices=range(1, 9), metavar="N")
    parser.add_argument("--log-interval", type=int, default=25)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if (
        args.precision == "bf16"
        and args.device.startswith("cuda")
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 was requested but this GPU does not support it")
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(
        (args.output / name).exists()
        for name in (
            "training_history.csv",
            "validation_history.csv",
            "latest.pt",
            "best.pt",
        )
    ):
        raise FileExistsError(
            "Use --resume or a new output directory to avoid mixing experiments"
        )
    (args.output / "arguments.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )

    train_loader, val_loader, _ = make_dataloaders(
        args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        variants_per_image=args.variants_per_image,
        base_seed=args.seed,
    )
    dataset = train_loader.dataset
    dataset.controlled = args.mask_strategy == "controlled"
    dataset.min_coverage, dataset.max_coverage = args.min_coverage, args.max_coverage
    if not 0 < args.min_coverage <= args.max_coverage < 1:
        raise ValueError("Invalid training coverage range")
    if dataset.controlled and any(
        not math.isclose(x * 100, round(x * 100))
        for x in (args.min_coverage, args.max_coverage)
    ):
        raise ValueError("Use whole percentage coverage bounds")
    if args.validation_manifest:
        fixed = ManifestInpaintingDataset(args.validation_manifest)
        if args.validation_fractions:
            fixed.rows = validation_subset(fixed.rows, args.validation_fractions)
        val_loader = DataLoader(
            fixed,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            pin_memory=device.type == "cuda",
        )
    elif args.validation_fractions:
        raise ValueError("Specify a validation manifest")
    if args.overfit_samples:
        subset = Subset(train_loader.dataset, range(args.overfit_samples))
        train_loader = DataLoader(
            subset, batch_size=min(args.batch_size, args.overfit_samples), shuffle=True
        )

    base = args.base_width
    config = EDMConfig(
        widths=(base, base * 2, base * 4, max(256, base * 4)),
        dropout=args.dropout,
        attention=not args.no_attention,
    )
    model = MicroscopyEDM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    ema = ExponentialMovingAverage(model, args.ema_decay)
    update = 0
    epoch = 0
    best = {"missing_MSE": math.inf, "spectrum_error": math.inf}

    if args.initialize_from:
        initial = torch.load(
            args.initialize_from, map_location="cpu", weights_only=False
        )
        if initial["model_config"] != model.config_dict:
            raise ValueError("Initial model configuration mismatch")
        model.load_state_dict(initial["ema"])
        ema.load_state_dict(initial["ema"])
        del initial
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["model_config"] != model.config_dict:
            raise ValueError(
                "resume checkpoint model configuration does not match command-line configuration"
            )
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        update = int(checkpoint["update"])
        epoch = int(checkpoint["epoch"])
        best.update(checkpoint.get("best", {}))

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} parameters={parameter_count:,} updates={update}/{args.max_updates}"
    )
    tracker = Tracker(args, device, parameter_count, update)
    running_loss = 0.0
    running_updates = 0

    if (
        dataset.controlled
        and args.resume
        and update == args.max_updates
        and tracker.history["validation"]
    ):
        tracker.report()
    histogram = Counter()
    if dataset.controlled and update == 0:
        save_checkpoint(
            args.output / "latest.pt",
            checkpoint_payload(model, ema, optimizer, update, epoch, best, args),
        )
    while update < args.max_updates:
        skip = 0
        if dataset.controlled and train_loader.generator is not None:
            epoch, skip = divmod(update, len(train_loader))
            train_loader.generator.manual_seed(args.seed + epoch)
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for batch_index, batch in enumerate(progress):
            if batch_index < skip:
                continue
            if dataset.controlled:
                histogram.update(
                    zip(
                        batch["metadata"]["damage_types"],
                        (round(float(x) * 100) for x in batch["metadata"]["coverage"]),
                    )
                )
            target = batch["target"].to(device, non_blocking=True)
            damaged = batch["damaged"].to(device, non_blocking=True)
            missing = batch["missing_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device, args.precision):
                loss = model.training_loss(target, damaged, missing)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at update {update}: {loss.item()}"
                )
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip
            )
            optimizer.step()
            ema.update(model)
            update += 1
            running_loss += float(loss.detach())
            running_updates += 1

            if update % args.log_interval == 0 or update == args.max_updates:
                mean_loss = running_loss / max(running_updates, 1)
                extra = {}
                if histogram:
                    total = sum(histogram.values())
                    extra["mean_coverage"] = sum(
                        k[1] * n for k, n in histogram.items()
                    ) / (100 * total)
                    for label in PATTERNS:
                        extra[label] = (
                            sum(n for (l, p), n in histogram.items() if l == label)
                            / total
                        )
                    with (args.output / "mask_counts.jsonl").open("a") as stream:
                        print(
                            json.dumps(
                                [update, [[l, p, n] for (l, p), n in histogram.items()]]
                            ),
                            file=stream,
                        )
                    histogram.clear()
                tracker.log(
                    "training",
                    update,
                    epoch=epoch,
                    loss=mean_loss,
                    grad_norm=float(gradient_norm),
                    **extra,
                    learning_rate=optimizer.param_groups[0]["lr"],
                )
                print(
                    f"update={update} loss={mean_loss:.6f} grad_norm={float(gradient_norm):.4f}"
                )
                running_loss = 0.0
                running_updates = 0

            should_validate = (
                update % args.validation_interval == 0 or update == args.max_updates
            )
            if should_validate:
                metrics = validate(
                    ema.module,
                    val_loader,
                    device,
                    args.precision,
                    args.validation_steps,
                    args.validation_samples,
                    args.validation_sigma_max,
                    args.seed + 10_000,
                    args.validation_limit,
                    tracker,
                    update,
                )
                if args.validation_fractions:
                    # Equal counts per condition make mean per-image MSE the balanced objective.
                    metrics["pooled_MSE"] = metrics["missing_MSE"]
                    metrics["missing_MSE"] = metrics["MSE"]
                print(
                    f"validation update={update} examples={int(metrics['examples'])} "
                    f"PSNR={metrics['PSNR']:.3f} SSIM={metrics['SSIM']:.5f} "
                    f"missing_MSE={metrics['missing_MSE']:.8f} spectrum_error={metrics['spectrum_error']:.6f}"
                )
                improved = metrics["missing_MSE"] < best["missing_MSE"] or (
                    math.isclose(
                        metrics["missing_MSE"], best["missing_MSE"], rel_tol=1e-6
                    )
                    and metrics["spectrum_error"] < best["spectrum_error"]
                )
                if args.validation_fractions:
                    improved = (metrics["missing_MSE"], metrics["spectrum_error"]) < (
                        best["missing_MSE"],
                        best["spectrum_error"],
                    )
                if improved:
                    best = {
                        "missing_MSE": metrics["missing_MSE"],
                        "spectrum_error": metrics["spectrum_error"],
                    }
                    save_checkpoint(
                        args.output / "best.pt",
                        checkpoint_payload(
                            model, ema, optimizer, update, epoch, best, args
                        ),
                    )
                tracker.log("validation", update, improved=int(improved), **metrics)
                model.train()

            if update % args.checkpoint_interval == 0 or update == args.max_updates:
                save_checkpoint(
                    args.output / "latest.pt",
                    checkpoint_payload(
                        model, ema, optimizer, update, epoch, best, args
                    ),
                )
            if should_validate:
                tracker.report()
            if update >= args.max_updates:
                break
        epoch += 1

    tracker.writer.close()
    print(f"training complete: best missing_MSE={best['missing_MSE']:.8f}")


if __name__ == "__main__":
    main()
