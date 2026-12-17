"""Entry point C: scanned-row score check (can scanned and unscanned rows be ranked together?).

In the scan loop every row gets a score after each frame: an unscanned row its line std, a
scanned row its observed prediction error (``error``), a constant ``c`` (``age``) or 0 (``zero``).
Both kinds of score must estimate the same thing: the error the row would have in the next frame
if it is not scanned. This script measures how well each does, on a sequence where the true next
frame is known (default: the val sequence, so no choice is made on the test sequence).

Masks: per budget N and frame t a seeded random set ``S_t`` of N rows, independent between frames.
For each triple of frames (t-1, t, t+1):

1. ``recon_{t-1}``: prediction of frame t-1 from ``S_{t-1}``, measured rows pasted.
2. Scores when the rows for t+1 are chosen: row in ``S_t``: ``e_r = RMS_x(frame_t -
   recon_{t-1})`` (``error``), ``c`` (``age``; median pure change of rows scanned in two
   consecutive frames, from the other triples, leaving out the triple and its two neighbours),
   0 (``zero``); row not in ``S_t``: line std ``sigma_r`` of frame t (calibrated).
3. Target: frame t+1 predicted with ``S_t`` scanned (target of the rows not in ``S_t``) and with N
   random rows from the complement of ``S_t`` scanned (target of the rows in ``S_t``);
   ``target_r = RMS_x(truth_{t+1} - mean_{t+1})``.

Metrics per budget (pooled over triples): ``r_err = median(e/target)`` over scanned rows,
``r_std = median(sigma/target)`` over unscanned rows, ``k = r_err / r_std`` (1 = same scale);
also split by rows scanned in t-1 too (``rescanned``: pure change) or not (``new``), and by the
frame gap of the step t -> t+1. Ranking per triple: Spearman of the combined score with the
target over all rows, and the overlap (Jaccard) of the top-N rows by score and by target, for
``error``, ``age``, ``zero`` and ``error_scaled`` (``e / k``, k fitted on the same data, so
in-sample). Decision rule (scan loop plan, section 4b): ``error`` if ``k`` is in ``k_range`` and its
top-N overlap is not below that of ``age``, else ``age`` with ``c``.

Outputs in ``<runs-dir>/<timestamp>_score_check_<sequence>/``: ``score_check.csv`` (one row per
budget and triple), ``rows.npz``, ``summary.json`` (with ``c`` and the decision per budget),
``figures/``, ``config.yaml``, ``meta.json``.

Usage::

    python -m scanning.score_check --config configs/scan/score_check.yaml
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
from scanning.metrics import rms, spearman
from scanning.output import start_run, write_csv, write_json
from scanning.plots import save_score_check_figures
from scanning.selection import line_std, paste_rows, row_rms
from scanning.sequence import Frame, load_frames

MODES = ("error", "age", "zero", "error_scaled")


def scan_sets(n_frames: int, height: int, n_rows: int, seed: int) -> np.ndarray:
    """``[T, H]`` bool: N random rows per frame, independent between frames (seeded)."""
    sets = np.zeros((n_frames, height), dtype=bool)
    for t in range(n_frames):
        rng = np.random.default_rng((seed, n_rows, t))
        sets[t, rng.choice(height, size=n_rows, replace=False)] = True
    return sets


def complement_sets(scanned: np.ndarray, n_rows: int, seed: int) -> np.ndarray:
    """``[T, H]`` bool: N random rows from the complement of each frame's scanned rows.

    Raises
    ------
    ValueError
        If a complement has fewer than N rows (N > H / 2).
    """
    sets = np.zeros_like(scanned)
    for t, row_set in enumerate(scanned):
        free = np.flatnonzero(~row_set)
        if free.size < n_rows:
            raise ValueError(
                f"complement has {free.size} rows, fewer than N = {n_rows}"
            )
        rng = np.random.default_rng((seed, n_rows, t, 1))
        sets[t, rng.choice(free, size=n_rows, replace=False)] = True
    return sets


@dataclass
class BudgetTriples:
    """Per-row quantities of every triple for one budget; arrays ``[n_triples, H]``.

    Attributes
    ----------
    n_rows : int
        Budget N.
    middle : np.ndarray
        ``[n_triples]`` index of frame t in the sequence.
    scanned, rescanned : np.ndarray
        Rows in ``S_t``; rows in ``S_t`` and ``S_{t-1}``.
    error, sigma, target : np.ndarray
        Observed error (scanned rows), line std (all rows), next-frame target (all rows).
    pure_change : np.ndarray
        ``[n_triples]`` RMS of ``truth_t - truth_{t-1}`` on the rescanned rows.
    c_loo : np.ndarray
        ``[n_triples]`` age constant from the other triples.
    """

    n_rows: int
    middle: np.ndarray
    scanned: np.ndarray
    rescanned: np.ndarray
    error: np.ndarray
    sigma: np.ndarray
    target: np.ndarray
    pure_change: np.ndarray
    c_loo: np.ndarray


def leave_out_median(values: np.ndarray, exclude: int) -> np.ndarray:
    """Median of ``values`` without the entry itself and its ``exclude`` neighbours each side."""
    out = np.empty(values.size)
    for i in range(values.size):
        keep = np.abs(np.arange(values.size) - i) > exclude
        kept = values[keep & np.isfinite(values)]
        out[i] = np.median(kept) if kept.size else np.nan
    return out


def budget_triples(
    inference: RowInference, truth: np.ndarray, n_rows: int, seed: int
) -> BudgetTriples:
    """Predict what one budget needs and collect the per-row quantities of every triple."""
    n_frames, height = truth.shape[:2]
    if n_frames < 3:
        raise ValueError("the score check needs at least 3 frames")
    sets = scan_sets(n_frames, height, n_rows, seed)
    others = complement_sets(sets, n_rows, seed)
    frames_in = np.concatenate([truth, truth[1:], truth[1:]])
    rows_in = np.concatenate([sets, sets[:-1], others[:-1]])
    mean, std = inference(frames_in, rows_in)
    if std is None:
        raise ValueError("the score check needs a model with a std")
    own_mean, own_std = mean[:n_frames], std[:n_frames]
    next_same = mean[n_frames : 2 * n_frames - 1]  # frame t+1 with S_t, index t
    next_other = mean[2 * n_frames - 1 :]  # frame t+1 with N rows outside S_t, index t

    middle = np.arange(1, n_frames - 1)
    recon_prev = paste_rows(own_mean[middle - 1], truth[middle - 1], sets[middle - 1])
    error = row_rms(truth[middle] - recon_prev)
    sigma = line_std(own_std[middle])
    target = np.where(
        sets[middle],
        row_rms(truth[middle + 1] - next_other[middle]),
        row_rms(truth[middle + 1] - next_same[middle]),
    )
    rescanned = sets[middle] & sets[middle - 1]
    pure = np.array(
        [
            rms(truth[t][rescanned[i]] - truth[t - 1][rescanned[i]])
            if rescanned[i].any()
            else np.nan
            for i, t in enumerate(middle)
        ]
    )
    return BudgetTriples(
        n_rows=n_rows,
        middle=middle,
        scanned=sets[middle],
        rescanned=rescanned,
        error=error,
        sigma=sigma,
        target=target,
        pure_change=pure,
        c_loo=leave_out_median(pure, exclude=1),
    )


def combined_scores(data: BudgetTriples, mode: str, k: float) -> np.ndarray:
    """``[n_triples, H]`` scores of all rows for a mode (see the module docstring)."""
    if mode == "error":
        scanned_score = data.error
    elif mode == "error_scaled":
        scanned_score = data.error / k
    elif mode == "age":
        scanned_score = np.broadcast_to(data.c_loo[:, None], data.error.shape)
    elif mode == "zero":
        scanned_score = np.zeros_like(data.error)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return np.where(data.scanned, scanned_score, data.sigma)


def top_n_overlap(score: np.ndarray, target: np.ndarray, n_rows: int) -> float:
    """Jaccard overlap of the top-N rows by score and by target (stable ties)."""
    top_score = set(np.argsort(-score, kind="stable")[:n_rows])
    top_target = set(np.argsort(-target, kind="stable")[:n_rows])
    return len(top_score & top_target) / len(top_score | top_target)


def _median_ratio(score: np.ndarray, target: np.ndarray, select: np.ndarray) -> float:
    """Median of score / target over selected rows with a positive target."""
    keep = select & (target > 0)
    return float(np.median(score[keep] / target[keep])) if keep.any() else np.nan


def scale_ratios(
    data: BudgetTriples, gaps: np.ndarray | None = None
) -> dict[str, float]:
    """``r_err``, ``r_err_rescanned``, ``r_err_new``, ``r_std``, ``r_age``, ``k``, ``k_age``.

    ``gaps`` (``[n_triples]`` bool) restricts the triples used.
    """
    use = np.ones(data.middle.size, dtype=bool) if gaps is None else gaps
    scanned, unscanned = data.scanned[use], ~data.scanned[use]
    target = data.target[use]
    age = np.broadcast_to(data.c_loo[use][:, None], target.shape)
    out = {
        "r_err": _median_ratio(data.error[use], target, scanned),
        "r_err_rescanned": _median_ratio(data.error[use], target, data.rescanned[use]),
        "r_err_new": _median_ratio(
            data.error[use], target, scanned & ~data.rescanned[use]
        ),
        "r_std": _median_ratio(data.sigma[use], target, unscanned),
        "r_age": _median_ratio(age, target, scanned),
    }
    out["k"] = out["r_err"] / out["r_std"]
    out["k_age"] = out["r_age"] / out["r_std"]
    return out


def triple_rows(
    data: BudgetTriples, frames: list[Frame], k: float
) -> list[dict[str, Any]]:
    """Rows of ``score_check.csv``: ranking metrics per triple."""
    rows = []
    scores = {mode: combined_scores(data, mode, k) for mode in MODES}
    for i, t in enumerate(data.middle):
        scanned = data.scanned[i]
        row: dict[str, Any] = {
            "budget": data.n_rows,
            "frame_prev": frames[t - 1].number,
            "frame": frames[t].number,
            "frame_next": frames[t + 1].number,
            "number_gap_next": frames[t + 1].number - frames[t].number,
            "dt_next_seconds": (frames[t + 1].time - frames[t].time).total_seconds(),
            "rescanned_rows": int(data.rescanned[i].sum()),
            "pure_change": data.pure_change[i],
            "c_loo": data.c_loo[i],
            "ratio_err": _median_ratio(data.error[i], data.target[i], scanned),
            "ratio_std": _median_ratio(data.sigma[i], data.target[i], ~scanned),
            "row_spearman_error": spearman(
                data.error[i][scanned], data.target[i][scanned]
            ),
        }
        for mode in MODES:
            row[f"spearman_{mode}"] = spearman(scores[mode][i], data.target[i])
            row[f"overlap_{mode}"] = top_n_overlap(
                scores[mode][i], data.target[i], data.n_rows
            )
        rows.append(row)
    return rows


def summarise_budget(
    data: BudgetTriples,
    rows: list[dict[str, Any]],
    frames: list[Frame],
    k_range: tuple[float, float],
) -> dict[str, Any]:
    """Scale ratios, ranking medians, ``c`` and the decision for one budget."""
    ratios = scale_ratios(data)
    gaps = np.array([frames[t + 1].number - frames[t].number for t in data.middle])
    by_gap = {
        f"gap{g}": {"triples": int((gaps == g).sum()), **scale_ratios(data, gaps == g)}
        for g in np.unique(gaps)
    }
    ranking = {}
    for mode in MODES:
        for metric in ("spearman", "overlap"):
            values = np.array([r[f"{metric}_{mode}"] for r in rows], dtype=np.float64)
            ranking[f"{metric}_{mode}"] = float(np.nanmedian(values))
    row_info = np.array([r["row_spearman_error"] for r in rows], dtype=np.float64)
    k = ratios["k"]
    error_ok = (
        k_range[0] <= k <= k_range[1]
        and ranking["overlap_error"] >= ranking["overlap_age"]
    )
    return {
        "triples": int(data.middle.size),
        **ratios,
        "by_gap": by_gap,
        "ranking": ranking,
        "row_spearman_error": float(np.nanmedian(row_info)),
        "c": float(np.nanmedian(data.pure_change)),
        "decision": "error" if error_ok else "age",
        "decision_reason": {
            "k_in_range": bool(k_range[0] <= k <= k_range[1]),
            "overlap_error_not_below_age": bool(
                ranking["overlap_error"] >= ranking["overlap_age"]
            ),
        },
    }


def row_arrays(
    results: list[BudgetTriples], frames: list[Frame]
) -> dict[str, np.ndarray]:
    """Per-row arrays for ``rows.npz`` (keys ``n<N>_<name>``) and the frame numbers."""
    arrays: dict[str, np.ndarray] = {
        "frame_numbers": np.array([f.number for f in frames])
    }
    for data in results:
        for name in (
            "middle", "scanned", "rescanned", "error", "sigma", "target", "pure_change",
            "c_loo",
        ):  # fmt: skip
            arrays[f"n{data.n_rows}_{name}"] = getattr(data, name)
    return arrays


def main(argv: list[str] | None = None) -> Path:
    """Run the score check; returns the run directory."""
    parser = common_args(
        "Scanned-row score check (script C).", "configs/scan/score_check.yaml"
    )
    args = parser.parse_args(argv)
    config = load_scan_config(args.config, args.overrides)
    frames = sequence_frames(config["sequence"])
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    truth = load_frames(frames)
    inference = build_inference(config, torch.device(args.device))
    run_dir = start_run(
        args.runs_dir,
        f"score_check_{sequence_name(config['sequence'])}",
        "scanning.score_check",
        config,
        inference,
        frames,
    )
    k_range = (float(config["k_range"][0]), float(config["k_range"][1]))
    results, all_rows, summary = [], [], {}
    for n_rows in [int(n) for n in config["budgets"]]:
        data = budget_triples(inference, truth, n_rows, int(config["seed"]))
        k = scale_ratios(data)["k"]
        rows = triple_rows(data, frames, k)
        summary[f"n{n_rows}"] = summarise_budget(data, rows, frames, k_range)
        results.append(data)
        all_rows += rows
    write_csv(run_dir / "score_check.csv", all_rows)
    np.savez_compressed(run_dir / "rows.npz", **row_arrays(results, frames))
    write_json(run_dir / "summary.json", summary)
    save_score_check_figures(run_dir / "figures", results, summary, config)
    for name, entry in summary.items():
        print(
            f"{name}: k = {entry['k']:.2f}, top-N overlap error "
            f"{entry['ranking']['overlap_error']:.2f} / age "
            f"{entry['ranking']['overlap_age']:.2f}, c = {entry['c']:.4f} -> "
            f"{entry['decision']}"
        )
    print(f"score check written to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
