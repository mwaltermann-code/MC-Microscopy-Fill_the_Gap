"""Entry point: train the inpainting U-Net in mode ``mean``, ``gaussian`` or ``prob``.

Creates a run directory ``<runs-dir>/YYYY-MM-DD_HHMMSS_<slug>/`` and writes into it:

- ``meta.json``, ``config.yaml``: provenance and resolved config;
- ``train_log.csv``: every ``train.log_every`` steps the loss terms, beta, learning rate,
  gradient norm and mean predicted std against the batch RMSE (also printed);
- ``metrics.csv``: per epoch the training means and the validation metrics (also printed);
- ``checkpoints/last.pt`` every epoch, ``checkpoints/best.pt`` by validation masked MSE of the
  mean (in ``prob`` mode the mean of ``train.val_samples`` prior samples, fixed seed);
- ``figures/panel_epoch_XXX.jpg`` every ``train.panel_every`` epochs and at the end;
  ``figures/curves.jpg`` at the end.

Usage::

    python -m training.train --config configs/dry_run.yaml --slug dry_prob [--set k=v ...]
    python -m training.train --config configs/dry_run.yaml --slug smoke --max-steps 5 \\
        --max-val-batches 2 --runs-dir /tmp/smoke_runs
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from evaluation.plots import save_curves, save_panel
from models.unet.prob_unet import ProbUNet
from training.config import load_config, resolve_path
from training.data import build_dataset, build_loader, selection_split
from training.losses import (
    beta_at,
    compute_loss,
    interval_factor,
    kl_diag_gaussians,
    masked_mean,
)
from training.run_dir import collect_meta, create_run_dir, write_run_files


class CsvLog:
    """Append rows to a CSV file; the columns are fixed by the first row.

    Parameters
    ----------
    path : Path
        CSV file (created on the first row).
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fields: list[str] | None = None

    def write(self, row: dict[str, Any]) -> None:
        """Append one row.

        Parameters
        ----------
        row : dict
            Values by column; must have the same keys as the first row.

        Raises
        ------
        ValueError
            If the keys differ from those of the first row.
        """
        if self.fields is None:
            self.fields = list(row)
            with self.path.open("w", newline="") as handle:
                csv.DictWriter(handle, self.fields).writeheader()
        if list(row) != self.fields:
            raise ValueError(
                f"{self.path.name}: columns {list(row)} differ from {self.fields}"
            )
        with self.path.open("a", newline="") as handle:
            csv.DictWriter(handle, self.fields).writerow(row)


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate factor: linear warm-up, then cosine decay to 0.

    Parameters
    ----------
    step : int
        Optimiser steps done so far.
    warmup_steps : int
        Length of the linear warm-up.
    total_steps : int
        Planned number of steps.

    Returns
    -------
    float
        Factor in [0, 1].
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def set_backends(optim: dict[str, Any]) -> None:
    """Set cuDNN autotuning and TF32 from the ``optim`` section of the config."""
    torch.backends.cudnn.benchmark = bool(optim["cudnn_benchmark"])
    torch.backends.cuda.matmul.allow_tf32 = bool(optim["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(optim["tf32"])


def to_device(
    batch: dict[str, Any], device: torch.device, channels_last: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move input, target and missing mask of a batch to the device.

    Returns
    -------
    x, target, missing : torch.Tensor
        ``[B, 2, H, W]`` (channels_last if asked), ``[B, 1, H, W]``, ``[B, 1, H, W]``.
    """
    x = batch["input"].to(device, non_blocking=True)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    target = batch["target"].to(device, non_blocking=True)
    missing = batch["missing_mask"].to(device, non_blocking=True)
    return x, target, missing


def autocast(device: torch.device, enabled: bool) -> torch.autocast:
    """bf16 autocast context for the forward pass."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def clip_gradients(model: nn.Module, max_norm: float) -> dict[str, float]:
    """Clip gradients by norm, separately for the variance head and the rest of the model.

    With a detached variance head the NLL gradient lives only in ``var_fcomb``. Clipping it
    together with the rest would let a large NLL gradient shrink the update of the mean.

    Parameters
    ----------
    model : nn.Module
        The model; ``model.var_fcomb`` is the separate variance head or None.
    max_norm : float
        Maximum gradient norm per group.

    Returns
    -------
    dict of float
        ``grad_norm`` (all parameters except the variance head) and, with a separate
        variance head, ``grad_norm_var``; both before clipping.

    Raises
    ------
    RuntimeError
        If a gradient norm is not finite.
    """
    head = getattr(model, "var_fcomb", None)
    head_ids = set() if head is None else {id(p) for p in head.parameters()}
    rest = [p for p in model.parameters() if id(p) not in head_ids]
    norms = {
        "grad_norm": float(
            nn.utils.clip_grad_norm_(rest, max_norm, error_if_nonfinite=True)
        )
    }
    if head is not None:
        norms["grad_norm_var"] = float(
            nn.utils.clip_grad_norm_(
                head.parameters(), max_norm, error_if_nonfinite=True
            )
        )
    return norms


def train_one_epoch(
    model: nn.Module,
    forward: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: dict[str, Any],
    device: torch.device,
    epoch: int,
    state: dict[str, int],
    train_log: CsvLog,
    max_steps: int | None,
) -> dict[str, float]:
    """Train for one epoch (or until ``max_steps`` optimiser steps in total).

    Parameters
    ----------
    model : nn.Module
        The model (for its parameters).
    forward : nn.Module
        The callable used for the forward pass (the model or its compiled version).
    loader : DataLoader
        Training loader.
    optimizer, scheduler
        Optimiser and per-step learning-rate schedule.
    config : dict
        Resolved config.
    device : torch.device
        Device.
    epoch : int
        0-based epoch index.
    state : dict
        Mutable training state; ``state["step"]`` counts optimiser steps.
    train_log : CsvLog
        Per-step log.
    max_steps : int, optional
        Stop when this many steps have been done in total.

    Returns
    -------
    dict
        Epoch means of the loss terms, prefixed ``train_``.
    """
    mode = config["model"]["mode"]
    loss_cfg, optim, train_cfg = config["loss"], config["optim"], config["train"]
    model.train()
    sums: dict[str, torch.Tensor] = {}
    n_batches = 0
    for index, batch in enumerate(loader):
        if max_steps is not None and state["step"] >= max_steps:
            break
        x, target, missing = to_device(batch, device, bool(optim["channels_last"]))
        progress = epoch + index / len(loader)
        beta = (
            beta_at(
                progress, float(loss_cfg["beta"]), float(loss_cfg["kl_warmup_epochs"])
            )
            if mode == "prob"
            else 0.0
        )
        with autocast(device, bool(optim["bf16"])):
            out = forward(x, target if mode == "prob" else None)
        terms = compute_loss(
            mode,
            out,
            target,
            missing,
            float(loss_cfg["lambda_nll"]),
            beta,
            loss_cfg.get("likelihood", "gaussian"),
        )
        optimizer.zero_grad(set_to_none=True)
        terms["loss"].backward()
        grad_norms = clip_gradients(model, float(optim["grad_clip"]))
        optimizer.step()
        scheduler.step()
        state["step"] += 1
        n_batches += 1
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + value.detach()
        if state["step"] == 1 or state["step"] % int(train_cfg["log_every"]) == 0:
            row = {"step": state["step"], "epoch": round(progress, 4), "beta": beta}
            row.update({key: float(value.detach()) for key, value in terms.items()})
            row["lr"] = scheduler.get_last_lr()[0]
            row.update(grad_norms)
            row["batch_rmse"] = math.sqrt(row["mse"])
            if out.get("logvar") is not None:
                std = torch.exp(0.5 * out["logvar"].detach().float())
                row["mean_pred_std"] = float(masked_mean(std, missing))
            train_log.write(row)
            print(
                "  step {step} ep {epoch:.2f} loss {loss:.4g} mse {mse:.4g} "
                "lr {lr:.2e} gnorm {grad_norm:.3g}".format(**row)
                + (
                    f" std {row['mean_pred_std']:.4f} rmse {row['batch_rmse']:.4f}"
                    if "mean_pred_std" in row
                    else ""
                ),
                flush=True,
            )
    if n_batches == 0:
        return {}
    return {f"train_{key}": float(value) / n_batches for key, value in sums.items()}


@torch.no_grad()
def validate(
    model: ProbUNet,
    loader: torch.utils.data.DataLoader,
    config: dict[str, Any],
    device: torch.device,
    max_batches: int | None,
) -> dict[str, float]:
    """Validation metrics, pooled over all missing pixels of the split.

    The prediction is the mean over ``train.val_samples`` prior samples in ``prob`` mode (fixed
    generator seed), the network output otherwise. Total variance = variance of the sample
    means + mean of the predicted variances.

    Parameters
    ----------
    model : ProbUNet
        Model (put into eval mode here).
    loader : DataLoader
        Validation loader.
    config : dict
        Resolved config.
    device : torch.device
        Device.
    max_batches : int, optional
        Use only this many batches.

    Returns
    -------
    dict
        ``val_mse``, ``val_psnr`` (data range 1) and, if a variance is predicted,
        ``val_coverage_<level>`` (share of missing pixels with |error| within the central
        interval of the unscaled predictive distribution, Gaussian or Laplace as in
        ``loss.likelihood``), ``val_rmse_std_ratio``; in ``prob`` mode also
        ``val_spread_share`` (share of the variance from the sample spread), ``val_kl``
        (nats per image), ``val_mse_post`` (z from the posterior) and ``val_mse_prior_single``
        (one prior sample).
    """
    mode = config["model"]["mode"]
    optim = config["optim"]
    level = float(config["eval"]["calibration_level"])
    z_level = interval_factor(config["loss"].get("likelihood", "gaussian"), level)
    generator = torch.Generator(device=device).manual_seed(int(config["seed"]))
    model.eval()
    sums: dict[str, torch.Tensor] = {}

    def add(key: str, value: torch.Tensor) -> None:
        sums[key] = sums.get(key, 0.0) + value.float()

    n_images = 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        x, target, missing = to_device(batch, device, bool(optim["channels_last"]))
        with autocast(device, bool(optim["bf16"])):
            means, logvars = model.sample(
                x, int(config["train"]["val_samples"]), generator
            )
        means = means.float()
        mean = means.mean(dim=0)
        error2 = (mean - target) ** 2
        add("count", missing.sum())
        add("error2", (error2 * missing).sum())
        if logvars is not None:
            spread = means.var(dim=0, unbiased=False)
            total = torch.exp(logvars.float()).mean(dim=0) + spread
            add("var", (total * missing).sum())
            add("spread", (spread * missing).sum())
            inside = error2.sqrt() <= z_level * total.sqrt()
            add("covered", (inside * missing).sum())
        if mode == "prob":
            add("error2_prior_single", ((means[0] - target) ** 2 * missing).sum())
            with autocast(device, bool(optim["bf16"])):
                out = model(x, target, generator=generator)
            add("error2_post", ((out["mean"].float() - target) ** 2 * missing).sum())
            kl = kl_diag_gaussians(
                out["post_mu"],
                out["post_log_sigma"],
                out["prior_mu"],
                out["prior_log_sigma"],
            )
            add("kl", kl.sum())
        n_images += x.shape[0]
    if n_images == 0:
        raise ValueError("validation saw no batches")
    totals = {key: float(value) for key, value in sums.items()}
    count = max(totals["count"], 1.0)
    result = {"val_mse": totals["error2"] / count}
    result["val_psnr"] = 10.0 * math.log10(1.0 / max(result["val_mse"], 1e-12))
    if "var" in totals:
        result[f"val_coverage_{round(level * 100)}"] = totals["covered"] / count
        result["val_rmse_std_ratio"] = math.sqrt(
            totals["error2"] / max(totals["var"], 1e-12)
        )
    if mode == "prob":
        result["val_spread_share"] = totals["spread"] / max(totals["var"], 1e-12)
        result["val_kl"] = totals["kl"] / n_images
        result["val_mse_post"] = totals["error2_post"] / count
        result["val_mse_prior_single"] = totals["error2_prior_single"] / count
    return result


@torch.no_grad()
def write_panel(
    model: ProbUNet,
    dataset: torch.utils.data.Dataset,
    config: dict[str, Any],
    device: torch.device,
    path: Path,
) -> None:
    """Save the image panel for the fixed validation images ``train.panel_indices``.

    Parameters
    ----------
    model : ProbUNet
        Model.
    dataset : Dataset
        Validation dataset.
    config : dict
        Resolved config.
    device : torch.device
        Device.
    path : Path
        Output .jpg.

    Raises
    ------
    IndexError
        If a panel index is outside the dataset.
    """
    indices = [int(i) for i in config["train"]["panel_indices"]]
    bad = [i for i in indices if not 0 <= i < len(dataset)]
    if bad:
        raise IndexError(
            f"train.panel_indices {bad} outside the val set (size {len(dataset)})"
        )
    samples = [dataset[i] for i in indices]
    x = torch.stack([s["input"] for s in samples]).to(device)
    generator = torch.Generator(device=device).manual_seed(int(config["seed"]))
    model.eval()
    n_draws = max(2, int(config["train"]["val_samples"]))
    with autocast(device, bool(config["optim"]["bf16"])):
        means, logvars = model.sample(x, n_draws, generator)
    means = means.float()
    mean = means.mean(dim=0)[:, 0].cpu().numpy()
    std = None
    if logvars is not None:
        total = torch.exp(logvars.float()).mean(dim=0) + means.var(
            dim=0, unbiased=False
        )
        std = total.sqrt()[:, 0].cpu().numpy()
    single = means[:2, :, 0].cpu().numpy() if means.shape[0] > 1 else None

    def stack(key: str) -> np.ndarray:
        return torch.stack([s[key][0] for s in samples]).numpy()

    save_panel(
        path,
        damaged=stack("damaged"),
        target=stack("target"),
        missing=stack("missing_mask"),
        mean=mean,
        samples=single,
        std=std,
        row_titles=[
            f"val {i}: {s['metadata']['damage_types']}\n"
            f"{100 * s['metadata']['coverage']:.0f} % missing"
            for i, s in zip(indices, samples, strict=True)
        ],
    )


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write a checkpoint atomically (temporary file, then rename)."""
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments; see the module docstring."""
    parser = argparse.ArgumentParser(description="Train the inpainting U-Net.")
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--slug", required=True, help="short run name")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--runs-dir", default="runs", help="parent of the run directory"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="stop after N steps"
    )
    parser.add_argument("--max-val-batches", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Train a model; returns the run directory.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (default: ``sys.argv``).

    Returns
    -------
    Path
        The run directory.

    Raises
    ------
    RuntimeError
        If CUDA is requested but not available.
    """
    args = parse_args(argv)
    config = load_config(args.config, args.set)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but not available; pass --device cpu to run on CPU"
        )
    seed = int(config["seed"])
    torch.manual_seed(seed)
    optim, train_cfg = config["optim"], config["train"]
    set_backends(optim)

    run_dir = create_run_dir(resolve_path(args.runs_dir), args.slug)
    (run_dir / "checkpoints").mkdir()
    (run_dir / "figures").mkdir()
    write_run_files(run_dir, config, collect_meta(seed, {"run_dir": str(run_dir)}))
    print(f"run directory: {run_dir}", flush=True)

    train_set = build_dataset(config, "train")
    val_split = selection_split(config)
    val_set = build_dataset(config, val_split)
    print(f"checkpoint selection on {val_split} ({len(val_set)} images)", flush=True)
    train_loader = build_loader(config, train_set, shuffle=True, seed=seed)
    val_loader = build_loader(config, val_set, shuffle=False)

    model = ProbUNet.from_config(config["model"]).to(device)
    if optim["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    forward = torch.compile(model) if optim["compile"] else model
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"mode {config['model']['mode']}, {n_params / 1e6:.2f} M parameters", flush=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim["lr"]),
        weight_decay=float(optim["weight_decay"]),
    )
    epochs = int(optim["epochs"])
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, round(float(optim["warmup_epochs"]) * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_steps, total_steps)
    )

    train_log = CsvLog(run_dir / "train_log.csv")
    metrics_log = CsvLog(run_dir / "metrics.csv")
    state = {"step": 0}
    best = math.inf
    panel_every = int(train_cfg["panel_every"])
    for epoch in range(epochs):
        start = time.perf_counter()
        train_set.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, forward, train_loader, optimizer, scheduler, config, device, epoch,
            state, train_log, args.max_steps,
        )  # fmt: skip
        val_stats = validate(model, val_loader, config, device, args.max_val_batches)
        stop = args.max_steps is not None and state["step"] >= args.max_steps
        last = stop or epoch == epochs - 1
        row = {"epoch": epoch + 1, "step": state["step"], **train_stats, **val_stats}
        row["lr"] = scheduler.get_last_lr()[0]
        row["epoch_time_s"] = time.perf_counter() - start
        metrics_log.write(row)
        print(
            f"epoch {epoch + 1}/{epochs}: "
            + " ".join(
                f"{k}={v:.4g}" for k, v in row.items() if k not in ("epoch", "step")
            ),
            flush=True,
        )
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch + 1,
            "step": state["step"],
            "config": config,
            "val_mse": val_stats["val_mse"],
        }
        save_checkpoint(run_dir / "checkpoints" / "last.pt", payload)
        if val_stats["val_mse"] < best:
            best = val_stats["val_mse"]
            save_checkpoint(run_dir / "checkpoints" / "best.pt", payload)
        if (epoch + 1) % panel_every == 0 or last:
            write_panel(
                model, val_set, config, device,
                run_dir / "figures" / f"panel_epoch_{epoch + 1:03d}.jpg",
            )  # fmt: skip
        if stop:
            print(f"stopped after {state['step']} steps (--max-steps)", flush=True)
            break
    save_curves(run_dir / "metrics.csv", run_dir / "figures" / "curves.jpg")
    print(f"done; best val_mse {best:.4g}; outputs in {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
