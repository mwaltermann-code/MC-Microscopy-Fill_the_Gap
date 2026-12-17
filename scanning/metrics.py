"""Metrics of the scanning scripts: frame change, std change, ranking, error vs std.

All images are in normalised units (raw / 65535). "Rows" arguments are ``[H]`` bool vectors that
select the rows a metric is computed on (e.g. rows masked in both frames).

Frames are stretched to the full range one by one, so two frames can differ by a contrast change
that is not a change of the sample; ``image_change`` therefore also reports the change after a
least-squares affine fit ``a * prev + b`` to the current frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import stats

from evaluation.predict import coverage
from scanning.selection import row_rms

# isort: split
# evaluate lives in src/, which the training package (imported above) puts on sys.path.
from evaluate import compute_metrics

COVERAGE_LEVEL = 0.9


def rms(values: np.ndarray) -> float:
    """Root mean square of all values."""
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def affine_fit(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    """``(a, b)`` minimising ``sum (a * prev + b - cur)^2`` over the image."""
    design = np.stack([prev.ravel(), np.ones(prev.size)], axis=1).astype(np.float64)
    (a, b), *_ = np.linalg.lstsq(design, cur.ravel().astype(np.float64), rcond=None)
    return float(a), float(b)


def image_change(prev: np.ndarray, cur: np.ndarray) -> dict[str, float]:
    """RMS change of a frame pair, raw and after the affine fit.

    Returns
    -------
    dict
        ``change_raw``, ``change_affine``, ``affine_a``, ``affine_b``.
    """
    a, b = affine_fit(prev, cur)
    return {
        "change_raw": rms(cur - prev),
        "change_affine": rms(cur - (a * prev + b)),
        "affine_a": a,
        "affine_b": b,
    }


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two flat arrays; NaN if one is constant or empty."""
    x, y = np.ravel(x).astype(np.float64), np.ravel(y).astype(np.float64)
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation of two flat arrays; NaN if one is constant or empty."""
    x, y = np.ravel(x), np.ravel(y)
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(stats.spearmanr(x, y).statistic)


def std_change(
    std_prev: np.ndarray, std_cur: np.ndarray, rows: np.ndarray
) -> dict[str, float]:
    """Change of the std map on the selected rows.

    Returns
    -------
    dict
        ``std_change_rms`` (RMS difference), ``std_change_rel`` (that divided by the mean std
        of both frames), ``std_pearson`` (correlation of the two maps).
    """
    prev, cur = std_prev[rows], std_cur[rows]
    change = rms(cur - prev)
    mean_std = float(np.mean(np.concatenate([prev.ravel(), cur.ravel()])))
    return {
        "std_change_rms": change,
        "std_change_rel": change / mean_std if mean_std > 0 else math.nan,
        "std_pearson": pearson(prev, cur),
    }


def top_overlap(
    score_a: np.ndarray, score_b: np.ndarray, rows: np.ndarray, m: int
) -> float:
    """Jaccard overlap of the top-``m`` rows by two scores, among the selected rows.

    Ties are taken in row order (stable sort), the same for both scores.
    """
    index = np.flatnonzero(rows)
    if not 1 <= m <= index.size:
        raise ValueError(f"m must be in 1..{index.size}, got {m}")
    top_a = set(index[np.argsort(-score_a[index], kind="stable")[:m]])
    top_b = set(index[np.argsort(-score_b[index], kind="stable")[:m]])
    return len(top_a & top_b) / len(top_a | top_b)


def error_std_ratios(
    truth_prev: np.ndarray,
    truth_cur: np.ndarray,
    mean_prev: np.ndarray,
    std_prev: np.ndarray,
    rows: np.ndarray,
) -> dict[str, float]:
    """Does the std of frame t-1 predict the error of frame t-1 and of frame t?

    On the selected rows (masked in t-1):
    ``ratio_same = RMS(truth_{t-1} - mean_{t-1}) / RMS(std_{t-1})``,
    ``ratio_next = RMS(truth_t - mean_{t-1}) / RMS(std_{t-1})``, and the Spearman correlation
    of the line std of t-1 with the true line error of t-1 (``row_spearman_same``) and of t
    (``row_spearman_next``).
    """
    std_rms = rms(std_prev[rows])
    error_same = truth_prev[rows] - mean_prev[rows]
    error_next = truth_cur[rows] - mean_prev[rows]
    line = row_rms(std_prev[rows])
    return {
        "ratio_same": rms(error_same) / std_rms if std_rms > 0 else math.nan,
        "ratio_next": rms(error_next) / std_rms if std_rms > 0 else math.nan,
        "row_spearman_same": spearman(line, row_rms(error_same)),
        "row_spearman_next": spearman(line, row_rms(error_next)),
    }


def coverage_90(
    truth: np.ndarray, mean: np.ndarray, std: np.ndarray, rows: np.ndarray
) -> float:
    """Share of pixels on the selected rows with ``|truth - mean| <= 1.645 * std``.

    The std is the calibrated one; the mean is clipped to [0, 1] as in the written files.
    """
    abs_err = np.abs(np.clip(mean[rows], 0.0, 1.0) - truth[rows])
    return coverage(abs_err.ravel(), std[rows].ravel(), COVERAGE_LEVEL)


def masked_mse(truth: np.ndarray, prediction: np.ndarray, rows: np.ndarray) -> float:
    """MSE on the selected rows (prediction clipped to [0, 1])."""
    diff = np.clip(prediction[rows], 0.0, 1.0) - truth[rows]
    return float(np.mean(np.square(diff, dtype=np.float64)))


def psnr(mse: float) -> float:
    """PSNR in dB for data range 1; infinite for a zero MSE."""
    return math.inf if mse == 0 else float(10.0 * math.log10(1.0 / mse))


def bootstrap_ci(
    columns: tuple[np.ndarray, ...],
    statistic: Callable[..., float],
    n_boot: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of a statistic, resampling along the first axis.

    Parameters
    ----------
    columns : tuple of np.ndarray
        Arrays with the same first axis (e.g. one value per frame); resampled together, so
        paired statistics keep their pairs.
    statistic : callable
        ``statistic(*columns) -> float``.
    n_boot : int
        Resamples.
    rng : np.random.Generator
        Generator of the resample indices.
    level : float
        Coverage of the interval.

    Returns
    -------
    tuple of float
        Lower and upper bound.
    """
    size = columns[0].shape[0]
    if size == 0 or any(c.shape[0] != size for c in columns):
        raise ValueError("columns must be non-empty and share their first axis")
    draws = np.empty(n_boot)
    for b in range(n_boot):
        index = rng.integers(0, size, size)
        draws[b] = statistic(*(c[index] for c in columns))
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return float(low), float(high)


def ssim_pearson(
    truth: np.ndarray, reconstruction: np.ndarray, rows: np.ndarray
) -> dict[str, float]:
    """SSIM and Pearson on the selected rows, as the team benchmark computes them.

    Uses ``evaluate.compute_metrics`` (SSIM map of the whole image averaged over the selected
    pixels; Pearson over the selected pixels); the reconstruction is clipped to [0, 1].

    Returns
    -------
    dict
        ``masked_ssim``, ``masked_pearson``.
    """
    mask = np.broadcast_to(rows[:, None], truth.shape)
    recon = np.clip(reconstruction, 0.0, 1.0).astype(np.float64)
    out = compute_metrics(truth.astype(np.float64), recon, mask)
    return {"masked_ssim": out["SSIM"], "masked_pearson": out["Pearson"]}
