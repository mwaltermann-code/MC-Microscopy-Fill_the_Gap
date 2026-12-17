"""Figures for training and evaluation runs (all saved as .jpg, as the team asks).

- ``save_panel``: a grid of example images, one row per image, columns
  masked input | ground truth | mean | samples | std | |error|. Input, truth, mean and samples
  of a row share one colour scale; std and |error| share another.
- ``save_curves``: learning curves from a run's ``metrics.csv``.

Evaluation figures (values in normalised height units, 0..1 = 0..65535):

- ``save_profiles``: line profiles along fully missing rows, truth vs mean with the central
  interval of the (calibrated) std and single samples.
- ``save_calibration``: observed coverage against the nominal level, and RMSE of the error
  against the predicted std in bins.
- ``save_mse_vs_coverage``: masked MSE per image against the share of missing pixels,
  coloured by damage types.
- ``save_spectra``: mean radial power spectrum of truth and reconstructions.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Percentiles that set the colour limits, so single outliers do not wash out the image.
_LOW_PCT, _HIGH_PCT = 1.0, 99.0


def save_panel(
    path: str | Path,
    damaged: np.ndarray,
    target: np.ndarray,
    missing: np.ndarray,
    mean: np.ndarray,
    samples: np.ndarray | None = None,
    std: np.ndarray | None = None,
    row_titles: list[str] | None = None,
) -> None:
    """Save an image panel of example reconstructions.

    Parameters
    ----------
    path : str or Path
        Output file (.jpg).
    damaged, target, missing, mean : np.ndarray
        ``[N, H, W]``; ``missing`` is 1 where pixels are missing.
    samples : np.ndarray, optional
        ``[S, N, H, W]`` single samples (``prob`` mode); omitted columns if None.
    std : np.ndarray, optional
        ``[N, H, W]`` predicted standard deviation; omitted column if None.
    row_titles : list of str, optional
        One label per row (e.g. the file name).
    """
    n_rows = damaged.shape[0]
    n_samples = 0 if samples is None else samples.shape[0]
    titles = ["masked input", "ground truth", "mean"]
    titles += [f"sample {i + 1}" for i in range(n_samples)]
    titles += (["std"] if std is not None else []) + ["|error| of mean"]
    fig, axes = plt.subplots(
        n_rows,
        len(titles),
        figsize=(2.6 * len(titles), 1.9 * n_rows),
        squeeze=False,
        layout="constrained",
    )
    for row in range(n_rows):
        miss = missing[row] > 0.5
        low, high = np.percentile(target[row], [_LOW_PCT, _HIGH_PCT])
        error = np.abs(mean[row] - target[row]) * miss
        spread_values = [error[miss]] + ([std[row][miss]] if std is not None else [])
        spread_values = np.concatenate(spread_values) if miss.any() else np.zeros(1)
        spread_high = max(float(np.percentile(spread_values, _HIGH_PCT)), 1e-6)
        images = [np.where(miss, np.nan, damaged[row]), target[row], mean[row]]
        images += [samples[s, row] for s in range(n_samples)]
        n_value_columns = len(images)
        images += ([std[row] * miss] if std is not None else []) + [error]
        shown_by_col = []
        for col, (ax, image) in enumerate(zip(axes[row], images, strict=True)):
            is_value = col < n_value_columns
            cmap = plt.get_cmap("viridis" if is_value else "magma").with_extremes(
                bad="red"
            )
            shown = ax.imshow(
                image,
                cmap=cmap,
                vmin=low if is_value else 0.0,
                vmax=high if is_value else spread_high,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            shown_by_col.append(shown)
            if row == 0:
                ax.set_title(titles[col], fontsize=9)
        # One colour bar per scale group, spanning the group's columns.
        for first, end in ((0, n_value_columns), (n_value_columns, len(images))):
            fig.colorbar(shown_by_col[first], ax=list(axes[row, first:end]), shrink=0.9)
        if row_titles is not None:
            axes[row, 0].set_ylabel(row_titles[row], fontsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _read_columns(metrics_csv: Path) -> dict[str, np.ndarray]:
    """Read a metrics CSV into float columns (empty cells become NaN)."""
    with metrics_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no rows in {metrics_csv}")
    return {
        key: np.array(
            [float(r[key]) if r[key] not in ("", None) else math.nan for r in rows]
        )
        for key in rows[0]
    }


def save_curves(metrics_csv: str | Path, path: str | Path) -> None:
    """Save learning curves from a ``metrics.csv`` written during training.

    Parameters
    ----------
    metrics_csv : str or Path
        Per-epoch metrics with an ``epoch`` column.
    path : str or Path
        Output file (.jpg).
    """
    columns = _read_columns(Path(metrics_csv))
    epoch = columns["epoch"]
    coverage = [key for key in columns if key.startswith("val_coverage_")]
    levels = tuple(int(key.rsplit("_", 1)[1]) / 100 for key in coverage)
    groups = [
        ("loss and masked MSE", ["train_loss", "train_mse", "val_mse"], True, None),
        (
            "calibration (unscaled)",
            [*coverage, "val_rmse_std_ratio"],
            False,
            (*levels, 1.0),
        ),
        ("latent", ["val_kl", "val_spread_share"], False, None),
    ]
    groups = [g for g in groups if any(k in columns for k in g[1])]
    fig, axes = plt.subplots(
        1, len(groups), figsize=(5 * len(groups), 3.6), squeeze=False
    )
    for ax, (title, keys, log_scale, references) in zip(axes[0], groups, strict=True):
        for key in keys:
            if key in columns and np.isfinite(columns[key]).any():
                ax.plot(epoch, columns[key], marker="o", markersize=3, label=key)
        for value in references or ():
            ax.axhline(value, color="grey", linewidth=0.8, linestyle="--")
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_profiles(
    path: str | Path,
    target: np.ndarray,
    missing: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray | None,
    samples: np.ndarray | None,
    picks: list[tuple[int, int, str]],
    level: float,
) -> None:
    """Save line profiles along missing rows.

    Parameters
    ----------
    path : str or Path
        Output file (.jpg).
    target, missing, mean : np.ndarray
        ``[N, H, W]``.
    std : np.ndarray, optional
        ``[N, H, W]`` calibrated std; draws the central ``level`` interval if given.
    samples : np.ndarray, optional
        ``[S, N, H, W]`` single samples.
    picks : list of (image index, row, title)
        Profiles to draw, one panel each.
    level : float
        Nominal level of the interval (e.g. 0.9 -> +-1.645 std).
    """
    z_level = statistics.NormalDist().inv_cdf(0.5 + level / 2)
    fig, axes = plt.subplots(
        len(picks),
        1,
        figsize=(11, 2.8 * len(picks)),
        squeeze=False,
        layout="constrained",
    )
    for ax, (index, row, title) in zip(axes[:, 0], picks, strict=True):
        x = np.arange(target.shape[-1])
        if std is not None:
            low = mean[index, row] - z_level * std[index, row]
            high = mean[index, row] + z_level * std[index, row]
            ax.fill_between(x, low, high, color="tab:blue", alpha=0.25, linewidth=0,
                            label=f"mean +- {z_level:.3g} std")  # fmt: skip
        for s in range(0 if samples is None else samples.shape[0]):
            ax.plot(x, samples[s, index, row], color="tab:orange", linewidth=0.7,
                    alpha=0.8, label="single samples" if s == 0 else None)  # fmt: skip
        ax.plot(x, mean[index, row], color="tab:blue", linewidth=1.2, label="mean")
        ax.plot(x, target[index, row], color="black", linewidth=1.0, label="truth")
        missing_share = missing[index, row].mean()
        ax.set_title(
            f"{title}; row {row}, {100 * missing_share:.0f} % missing", fontsize=9
        )
        ax.set_xlabel("column")
        ax.set_ylabel("height (normalised)")
        ax.legend(fontsize=7, ncol=4)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_calibration(
    path: str | Path,
    outputs: dict[str, tuple[np.ndarray, np.ndarray, float]],
    n_bins: int = 20,
) -> None:
    """Save the calibration figure for one or more outputs.

    Parameters
    ----------
    path : str or Path
        Output file (.jpg).
    outputs : dict
        Output name -> (|error|, unscaled std, scale s), the arrays over all missing pixels.
    n_bins : int
        Number of std bins (equal counts) in the right panel.
    """
    levels = np.linspace(0.05, 0.99, 40)
    z_levels = np.array([statistics.NormalDist().inv_cdf(0.5 + p / 2) for p in levels])
    fig, (ax_cov, ax_bin) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ax_cov.plot([0, 1], [0, 1], color="grey", linewidth=0.8, linestyle="--")
    for (name, (abs_err, std, scale)), color in zip(
        outputs.items(), ["tab:blue", "tab:orange", "tab:green"], strict=False
    ):
        ratio = np.sort(abs_err / std)
        for factor, style, tag in (
            (1.0, ":", "unscaled"),
            (scale, "-", f"s = {scale:.3g}"),
        ):
            observed = (
                np.searchsorted(ratio, factor * z_levels, side="right") / ratio.size
            )
            ax_cov.plot(levels, observed, style, color=color, label=f"{name}, {tag}")
        order = np.argsort(std)
        bins = np.array_split(order, n_bins)
        mean_std = np.array([scale * std[b].mean() for b in bins])
        rmse = np.array([np.sqrt(np.mean(abs_err[b] ** 2)) for b in bins])
        ax_bin.plot(
            mean_std, rmse, "o-", color=color, markersize=3, label=f"{name} (scaled)"
        )
    ax_cov.set_xlabel("nominal level")
    ax_cov.set_ylabel("observed coverage")
    ax_cov.set_title("coverage of the central interval")
    ax_cov.legend(fontsize=7)
    lims = [min(ax_bin.get_xlim()[0], ax_bin.get_ylim()[0]),
            max(ax_bin.get_xlim()[1], ax_bin.get_ylim()[1])]  # fmt: skip
    ax_bin.plot(lims, lims, color="grey", linewidth=0.8, linestyle="--")
    ax_bin.set_xscale("log")
    ax_bin.set_yscale("log")
    ax_bin.set_xlabel("predicted std (bin mean)")
    ax_bin.set_ylabel("RMSE of the error in the bin")
    ax_bin.set_title(f"error vs std ({n_bins} bins of equal size)")
    ax_bin.legend(fontsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_mse_vs_coverage(
    path: str | Path, coverage: np.ndarray, mse: np.ndarray, damage_types: list[str]
) -> None:
    """Save masked MSE per image against the share of missing pixels.

    Parameters
    ----------
    path : str or Path
        Output file (.jpg).
    coverage, mse : np.ndarray
        ``[N]`` share of missing pixels and masked MSE (normalised units).
    damage_types : list of str
        ``N`` labels such as ``lines+random_rows``; one colour per distinct set of types
        (the order within a label is ignored).
    """
    damage_types = ["+".join(sorted(label.split("+"))) for label in damage_types]
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    labels = sorted(set(damage_types))
    cmap = plt.get_cmap("tab20")
    for i, label in enumerate(labels):
        sel = np.array([d == label for d in damage_types])
        ax.scatter(coverage[sel], mse[sel], s=14, color=cmap(i % 20), label=label)
    ax.set_yscale("log")
    ax.set_xlabel("share of missing pixels")
    ax.set_ylabel("masked MSE (normalised)")
    ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def radial_power_spectrum(image: np.ndarray) -> np.ndarray:
    """Radially averaged power spectrum of a 2-D image (DC term excluded).

    Parameters
    ----------
    image : np.ndarray
        ``[H, W]``.

    Returns
    -------
    np.ndarray
        Power per integer radius 1 .. min(H, W) // 2 - 1.
    """
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean()))) ** 2
    height, width = image.shape
    y, x = np.indices((height, width))
    radius = np.hypot(y - height // 2, x - width // 2).astype(int)
    n = min(height, width) // 2
    sums = np.bincount(radius.ravel(), spectrum.ravel(), minlength=n + 1)[1:n]
    counts = np.bincount(radius.ravel(), minlength=n + 1)[1:n]
    return sums / np.maximum(counts, 1)


def save_spectra(path: str | Path, images: dict[str, np.ndarray]) -> None:
    """Save the mean radial power spectrum of several image stacks.

    Parameters
    ----------
    path : str or Path
        Output file (.jpg).
    images : dict
        Name -> ``[N, H, W]`` stack (e.g. truth, mean, single sample).
    """
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    styles = ["-", "--", ":", "-."]
    for i, (name, stack) in enumerate(images.items()):
        power = np.mean([radial_power_spectrum(image) for image in stack], axis=0)
        ax.plot(np.arange(1, power.size + 1), power, styles[i % 4], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("spatial frequency (radius in Fourier pixels)")
    ax.set_ylabel("mean power")
    ax.set_title("radial power spectrum (whole image, measured pixels pasted)")
    ax.legend()
    fig.savefig(path, dpi=110)
    plt.close(fig)
