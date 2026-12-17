"""Entry point A: frame-change check (does the std of one frame rank the rows of the next?).

For each budget N, one seeded set of N random rows is scanned in **every** frame of a sequence;
the model predicts every frame from those rows (mean and calibrated std). Then, for pairs of
frames (t-1, t) at lags 1..3 and for a reference of far-apart pairs (frames at least
``far_min_distance`` positions apart, drawn at random):

1. image change: RMS(truth_t - truth_{t-1}), raw and after an affine fit (contrast stretch);
2. std change on the masked rows: RMS difference, relative to the mean std, Pearson;
3. ranking persistence: Spearman of the line std of both frames over the masked rows, and the
   overlap (Jaccard) of the top-M rows for M = ``top_fractions`` of the masked rows;
4. next-frame error vs std: ``ratio_same`` / ``ratio_next`` and the Spearman of the line std of
   t-1 with the true line error of t-1 and of t (``scanning.metrics.error_std_ratios``);
5. pure change of the scanned rows: RMS(truth_t - truth_{t-1}) on them.

Per frame: coverage_90 of the calibrated std and PSNR on the masked rows.

Outputs in ``<runs-dir>/<timestamp>_frame_change_<sequence>/``: ``pairs.csv``, ``frames.csv``,
``rows.npz`` (per-row arrays for the figures), ``summary.json`` (median and quartiles of every
pair metric per budget and lag, and of the far pairs), ``figures/``, ``config.yaml``,
``meta.json``.

Usage::

    python -m scanning.frame_change --config configs/scan/frame_change.yaml
    python -m scanning.frame_change --set sequence.group=date:2020-06-16
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scanning.config import (
    build_inference,
    common_args,
    load_scan_config,
    sequence_frames,
    sequence_name,
)
from scanning.inference import RowInference
from scanning.metrics import (
    coverage_90,
    error_std_ratios,
    image_change,
    masked_mse,
    psnr,
    rms,
    spearman,
    std_change,
    top_overlap,
)
from scanning.output import start_run, write_csv, write_json
from scanning.plots import save_frame_change_figures
from scanning.selection import line_std, random_rows, row_rms
from scanning.sequence import Frame, load_frames


@dataclass
class BudgetResult:
    """Predictions of a sequence with one fixed row mask.

    Attributes
    ----------
    n_rows : int
        Rows scanned per frame.
    scanned : np.ndarray
        ``[H]`` bool, the same in every frame.
    mean, std : np.ndarray
        ``[T, H, W]``; std calibrated, None for a model without std.
    """

    n_rows: int
    scanned: np.ndarray
    mean: np.ndarray
    std: np.ndarray | None


def fixed_masks(budgets: list[int], height: int, seed: int) -> dict[int, np.ndarray]:
    """One seeded random row set per budget (seed ``seed + N``, so each is reproducible)."""
    return {n: random_rows(height, n, np.random.default_rng(seed + n)) for n in budgets}


def predict_budgets(
    inference: RowInference, truth: np.ndarray, masks: dict[int, np.ndarray]
) -> list[BudgetResult]:
    """Predict every frame with each budget's fixed mask, all in one batched call."""
    frames_t = truth.shape[0]
    stacked = np.concatenate([truth for _ in masks])
    scanned = np.concatenate([np.tile(m, (frames_t, 1)) for m in masks.values()])
    mean, std = inference(stacked, scanned)
    results = []
    for k, (n, mask) in enumerate(masks.items()):
        part = slice(k * frames_t, (k + 1) * frames_t)
        results.append(
            BudgetResult(n, mask, mean[part], None if std is None else std[part])
        )
    return results


def chance_overlap(m: int, k: int) -> float:
    """Expected Jaccard overlap of two random top-``m`` sets out of ``k`` rows (approx.)."""
    inter = m * m / k
    return inter / (2 * m - inter)


def pair_metrics(
    truth: np.ndarray,
    result: BudgetResult,
    i: int,
    j: int,
    top_fractions: list[float],
) -> dict[str, float]:
    """All pair metrics of frames i (earlier) and j (see the module docstring)."""
    masked = ~result.scanned
    row: dict[str, float] = dict(image_change(truth[i], truth[j]))
    row["scanned_change"] = rms(truth[j][result.scanned] - truth[i][result.scanned])
    if result.std is None:
        return row
    row.update(std_change(result.std[i], result.std[j], masked))
    line_i, line_j = line_std(result.std[i]), line_std(result.std[j])
    row["rank_spearman"] = spearman(line_i[masked], line_j[masked])
    for frac in top_fractions:
        m = max(1, round(frac * int(masked.sum())))
        row[f"top_overlap_{round(100 * frac)}"] = top_overlap(line_i, line_j, masked, m)
    row.update(
        error_std_ratios(truth[i], truth[j], result.mean[i], result.std[i], masked)
    )
    return row


def far_pairs(
    n_frames: int, min_distance: int, n_pairs: int, seed: int
) -> list[tuple[int, int]]:
    """Random pairs (i, j), i < j, at least ``min_distance`` positions apart."""
    candidates = [
        (i, j) for i in range(n_frames) for j in range(i + min_distance, n_frames)
    ]
    if not candidates:
        return []
    rng = np.random.default_rng(seed)
    take = rng.choice(
        len(candidates), size=min(n_pairs, len(candidates)), replace=False
    )
    return [candidates[k] for k in sorted(take)]


def pair_rows(
    truth: np.ndarray,
    frames: list[Frame],
    results: list[BudgetResult],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rows of ``pairs.csv``: every budget, lag and far pair."""
    top_fractions = [float(f) for f in config["top_fractions"]]
    far = far_pairs(
        len(frames),
        int(config["far_min_distance"]),
        int(config["far_pairs"]),
        int(config["seed"]),
    )
    rows = []
    for result in results:
        pairs = [
            ("lag", i, i + lag)
            for lag in config["lags"]
            for i in range(len(frames) - int(lag))
        ] + [("far", i, j) for i, j in far]
        for kind, i, j in pairs:
            dt = (frames[j].time - frames[i].time).total_seconds()
            rows.append(
                {
                    "budget": result.n_rows,
                    "kind": kind,
                    "lag": j - i,
                    "frame_prev": frames[i].number,
                    "frame": frames[j].number,
                    "dt_seconds": dt,
                    "number_gap": frames[j].number - frames[i].number,
                    **pair_metrics(truth, result, i, j, top_fractions),
                }
            )
    return rows


def frame_rows(
    truth: np.ndarray, frames: list[Frame], results: list[BudgetResult]
) -> list[dict[str, Any]]:
    """Rows of ``frames.csv``: PSNR, coverage and mean line std per budget and frame."""
    rows = []
    for result in results:
        masked = ~result.scanned
        for t, frame in enumerate(frames):
            row: dict[str, Any] = {
                "budget": result.n_rows,
                "frame": frame.number,
                "masked_psnr": psnr(masked_mse(truth[t], result.mean[t], masked)),
            }
            if result.std is not None:
                row["coverage_90"] = coverage_90(
                    truth[t], result.mean[t], result.std[t], masked
                )
                row["mean_line_std"] = float(np.mean(line_std(result.std[t])[masked]))
            rows.append(row)
    return rows


def row_arrays(
    truth: np.ndarray, frames: list[Frame], results: list[BudgetResult]
) -> dict[str, np.ndarray]:
    """Per-row arrays for the figures (``rows.npz``).

    Keys: ``frame_numbers`` [T]; ``row_change`` [T-1, H] (RMS truth change per row, lag 1);
    per budget N: ``n<N>_scanned`` [H], ``n<N>_line_error`` [T, H] (true line error of the
    frame), ``n<N>_line_error_next`` [T-1, H] (truth_t - mean_{t-1}) and, with a std,
    ``n<N>_line_std`` [T, H].
    """
    arrays = {
        "frame_numbers": np.array([f.number for f in frames]),
        "row_change": row_rms(truth[1:] - truth[:-1]),
    }
    for r in results:
        key = f"n{r.n_rows}"
        arrays[f"{key}_scanned"] = r.scanned
        arrays[f"{key}_line_error"] = row_rms(truth - r.mean)
        arrays[f"{key}_line_error_next"] = row_rms(truth[1:] - r.mean[:-1])
        if r.std is not None:
            arrays[f"{key}_line_std"] = line_std(r.std)
    return arrays


_ID_KEYS = ("budget", "kind", "lag", "frame_prev", "frame", "dt_seconds", "number_gap")


def summarise_pairs(
    rows: list[dict[str, Any]], height: int, top_fractions: list[float]
) -> dict[str, Any]:
    """Median and quartiles of every pair metric per budget, for each lag and the far pairs."""
    summary: dict[str, Any] = {}
    for budget in sorted({r["budget"] for r in rows}):
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r["budget"] == budget:
                name = "far" if r["kind"] == "far" else f"lag{r['lag']}"
                groups.setdefault(name, []).append(r)
        entry: dict[str, Any] = {}
        for name, members in groups.items():
            metrics = [k for k in members[0] if k not in _ID_KEYS]
            stats = {"pairs": len(members)}
            for key in metrics:
                values = np.array([m[key] for m in members], dtype=np.float64)
                values = values[np.isfinite(values)]
                if values.size:
                    q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
                    stats[key] = {"median": q50, "q25": q25, "q75": q75}
            entry[name] = stats
        masked = height - budget
        entry["chance_top_overlap"] = {
            f"top_overlap_{round(100 * f)}": chance_overlap(
                max(1, round(f * masked)), masked
            )
            for f in top_fractions
        }
        summary[f"n{budget}"] = entry
    return summary


def main(argv: list[str] | None = None) -> Path:
    """Run the frame-change check; returns the run directory."""
    parser = common_args(
        "Frame-change check (script A).", "configs/scan/frame_change.yaml"
    )
    args = parser.parse_args(argv)
    config = load_scan_config(args.config, args.overrides)
    device = torch.device(args.device)
    frames = sequence_frames(config["sequence"])
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    truth = load_frames(frames)
    height = truth.shape[1]
    budgets = [int(n) for n in config["budgets"]]
    inference = build_inference(config, device)

    run_dir = start_run(
        args.runs_dir,
        f"frame_change_{sequence_name(config['sequence'])}",
        "scanning.frame_change",
        config,
        inference,
        frames,
    )

    masks = fixed_masks(budgets, height, int(config["seed"]))
    results = predict_budgets(inference, truth, masks)
    pairs = pair_rows(truth, frames, results, config)
    write_csv(run_dir / "pairs.csv", pairs)
    per_frame = frame_rows(truth, frames, results)
    write_csv(run_dir / "frames.csv", per_frame)
    arrays = row_arrays(truth, frames, results)
    np.savez_compressed(run_dir / "rows.npz", **arrays)
    top_fractions = [float(f) for f in config["top_fractions"]]
    summary = summarise_pairs(pairs, height, top_fractions)
    write_json(run_dir / "summary.json", summary)
    if results[0].std is not None:
        save_frame_change_figures(
            run_dir / "figures",
            truth,
            frames,
            results,
            pairs,
            per_frame,
            summary,
            config,
        )
    print(f"frame-change check written to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
