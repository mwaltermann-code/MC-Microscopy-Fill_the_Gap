"""Entry point B: scan loop simulation (which row selection rule reconstructs a sequence best?).

A microscope scans a sequence of frames and can measure only N of the H rows per frame; the
model fills in the rest. The loop, for each budget N, selection rule and repeat:

1. frame 0: N random rows (seeded; the same for every rule of a budget and repeat);
2. the model predicts the frame from its scanned rows (mean and calibrated std);
3. the rule updates its stored row scores (``scanning.selection.rule_scores``): in the method
   ``std_grid`` every unscanned row gets its line std and every scanned row its earlier score
   times ``decay``;
4. the rule chooses the rows of the next frame (``scanning.selection.rule_rows``) from
   information up to the current frame only (no ground truth). ``std_grid`` puts
   ``grid_share`` of the N rows on a shifting evenly spaced grid and takes the rest as the rows
   with the highest scores; the baselines are ``random`` and ``regular`` rows.

In all outputs ``std_grid`` is named by the config key ``method_label`` (e.g. ``unet``; set it
to the name of the model whose std drives the selection). Seeds depend on the rule, not on the
label, so renaming does not change the results.

All rules, budgets and repeats of one frame go through the model in one batched call.

Metrics per frame (``frames.csv``): MSE, PSNR, SSIM and Pearson on the unscanned rows (SSIM and
Pearson as in the team benchmark, ``evaluate.compute_metrics``), MSE over the whole image
with the measured rows pasted, coverage_90 of the calibrated std and the mean line std on the
unscanned rows, the share of rows also scanned in the previous frame, the largest number of
frames any row has gone unscanned, and the frame gap of the step. ``summary.csv``: per budget
and rule the mean over frames 1..T-1 (and repeats), with a bootstrap interval over frames for
MSE, PSNR and SSIM, and the paired difference of the MSE to ``random`` and to ``regular``
(absolute and relative) with its bootstrap interval. The figure ``comparison.png`` sets the
method against the two baselines; ``panel_n<N>.png`` shows one frame for every rule.

Outputs in ``<runs-dir>/<timestamp>_scan_<sequence>/``: ``frames.csv``, ``summary.csv``,
``history.npz`` (scan history per rule and budget, key ``<name>_n<N>``, ``[repeats, T, H]``
bool), ``panel.npz`` (data of the panel figures, read by ``scanning.compare``), ``figures/``,
optionally ``maps/<name>_n<N>/{recon,std}/`` (float32 tif in raw units, measured rows pasted,
repeat 0 only), ``config.yaml``, ``meta.json``. ``scanning.compare`` puts several such runs
(other models on the same sequence) into one set of figures.

Usage::

    python -m scanning.simulate --config configs/scan/simulate.yaml
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.predict import to_raw
from scanning.config import (
    build_inference,
    common_args,
    load_scan_config,
    sequence_frames,
    sequence_name,
)
from scanning.inference import RowInference
from scanning.metrics import bootstrap_ci, coverage_90, masked_mse, psnr, ssim_pearson
from scanning.output import start_run, write_csv, write_json
from scanning.plots import save_simulate_figures
from scanning.selection import (
    RULES,
    STD_RULES,
    line_std,
    paste_rows,
    random_rows,
    rule_rows,
    rule_scores,
)
from scanning.sequence import Frame, load_frames

BASELINES = ("random", "regular")
INTERVAL_METRICS = ("masked_mse", "masked_psnr", "masked_ssim")
SUMMARY_METRICS = (
    "masked_mse",
    "masked_psnr",
    "masked_ssim",
    "masked_pearson",
    "full_mse",
    "coverage_90",
    "mean_line_std",
    "rescanned_share",
)
PanelData = dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray | None]]
"""``(budget, name) -> (scanned [H], mean [H, W], std [H, W] or None)`` of the panel frame."""


@dataclass(frozen=True)
class RuleParams:
    """Parameters of the selection rules (config keys of the same names).

    Attributes
    ----------
    decay : float
        Factor per scan on a scanned row's score.
    grid_share : float
        Share of N on the grid in ``std_grid``.
    """

    decay: float
    grid_share: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> RuleParams:
        """Parameters from a scan loop config."""
        return cls(
            float(config["decay"]),
            float(config["grid_share"]),
        )


@dataclass
class LoopState:
    """State of one loop (budget, rule, repeat) along the sequence.

    Attributes
    ----------
    rule : str
        Selection rule.
    name : str
        Name of the rule in the outputs (``method_label`` for ``std_grid``).
    n_rows : int
        Budget N.
    repeat : int
        Repeat index (seeds of frame 0, random rows and ties).
    first : np.ndarray
        ``[H]`` bool, rows of frame 0.
    rng : np.random.Generator
        Generator of the rule.
    scores : np.ndarray, optional
        ``[H]`` stored scores after the last frame.
    recon : np.ndarray, optional
        ``[H, W]`` reconstruction of the last frame (measured rows pasted).
    since : np.ndarray
        ``[H]`` frames since each row was last scanned (0 = scanned in the last frame).
    history : list of np.ndarray
        ``[H]`` bool scanned rows of every frame so far.
    """

    rule: str
    name: str
    n_rows: int
    repeat: int
    first: np.ndarray
    rng: np.random.Generator
    scores: np.ndarray | None = None
    recon: np.ndarray | None = None
    since: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    history: list[np.ndarray] = field(default_factory=list)

    @property
    def key(self) -> str:
        """``<name>_n<N>``."""
        return f"{self.name}_n{self.n_rows}"


def first_rows(height: int, n_rows: int, seed: int, repeat: int) -> np.ndarray:
    """``[H]`` bool: the random rows of frame 0 for a budget and repeat."""
    return random_rows(height, n_rows, np.random.default_rng((seed, repeat, n_rows)))


def rule_seed(rule: str) -> int:
    """Seed component of a rule from its name, so adding rules does not change other draws."""
    return zlib.crc32(rule.encode())


def loop_states(
    rules: list[str],
    budgets: list[int],
    repeats: int,
    height: int,
    seed: int,
    names: dict[str, str] | None = None,
) -> list[LoopState]:
    """One state per budget, rule and repeat (in that nesting order).

    ``names`` maps a rule to its name in the outputs (default: the rule itself).
    """
    names = names or {}
    states = []
    for n_rows in budgets:
        for repeat in range(repeats):
            first = first_rows(height, n_rows, seed, repeat)
            for rule in rules:
                rng = np.random.default_rng((seed, repeat, n_rows, rule_seed(rule)))
                since = np.zeros(height, dtype=np.int64)
                name = names.get(rule, rule)
                states.append(
                    LoopState(rule, name, n_rows, repeat, first, rng, since=since)
                )
    return states


def run_loop(
    inference: RowInference,
    truth: np.ndarray,
    states: list[LoopState],
    params: RuleParams,
) -> Iterator[tuple[int, LoopState, np.ndarray, np.ndarray | None]]:
    """Run all loops along the sequence.

    Yields ``(t, state, mean, std)`` for every frame t and state, after the state has been
    updated with frame t (``state.history[-1]`` are the rows scanned in t, ``state.recon`` the
    reconstruction of t). The rows of frame t are chosen before frame t is used.
    """
    n_frames = truth.shape[0]
    for t in range(n_frames):
        masks = np.stack(
            [
                s.first.copy()
                if t == 0
                else rule_rows(
                    s.rule,
                    t,
                    s.n_rows,
                    s.scores,
                    truth.shape[1],
                    s.rng,
                    grid_share=params.grid_share,
                )
                for s in states
            ]
        )
        frames_in = np.broadcast_to(truth[t], (len(states), *truth.shape[1:]))
        mean, std = inference(frames_in, masks)
        for i, state in enumerate(states):
            scanned = masks[i]
            std_i = None if std is None else std[i]
            state.scores = rule_scores(
                state.rule, state.scores, scanned, std_i, params.decay
            )  # fmt: skip
            state.recon = paste_rows(mean[i], truth[t], scanned)
            state.since = np.where(scanned, 0, state.since + 1)
            state.history.append(scanned)
            yield t, state, mean[i], std_i


def frame_metrics(
    truth: np.ndarray, state: LoopState, mean: np.ndarray, std: np.ndarray | None
) -> dict[str, float]:
    """Metrics of the last frame of a loop (see the module docstring)."""
    scanned = state.history[-1]
    masked = ~scanned
    mse = masked_mse(truth, mean, masked)
    row: dict[str, float] = {
        "masked_mse": mse,
        "masked_psnr": psnr(mse),
        **ssim_pearson(truth, state.recon, masked),
        "full_mse": masked_mse(truth, state.recon, np.ones_like(scanned)),
        "max_unscanned_run": int(state.since.max()),
    }
    if std is not None:
        row["coverage_90"] = coverage_90(truth, mean, std, masked)
        row["mean_line_std"] = float(np.mean(line_std(std)[masked]))
    if len(state.history) > 1:
        row["rescanned_share"] = float(
            np.sum(scanned & state.history[-2]) / state.n_rows
        )
    return row


def write_maps(
    folder: Path, frame: Frame, truth: np.ndarray, state: LoopState, mean: np.ndarray,
    std: np.ndarray | None,
) -> None:  # fmt: skip
    """Reconstruction and calibrated std of one frame as float32 tif in raw units."""
    import tifffile

    from data.data_pipeline import UINT16_SCALE

    missing = np.broadcast_to(~state.history[-1][:, None], truth.shape).astype(
        np.float32
    )
    recon, std_raw = to_raw(mean, std, truth * UINT16_SCALE, missing, 1.0)
    stem = frame.name.split(".")[0]
    for kind, image in (("recon", recon), ("std", std_raw)):
        if image is None:
            continue
        target = folder / state.key / kind
        target.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(target / f"{stem}.tif", image, photometric="minisblack")


def _per_frame(
    rows: list[dict[str, Any]], rule: str, n_rows: int, key: str, n_frames: int
) -> np.ndarray:
    """``[T-1]`` mean over repeats of a metric for frames 1..T-1 (NaN where missing)."""
    values = np.full((n_frames - 1,), np.nan)
    sums = np.zeros(n_frames - 1)
    counts = np.zeros(n_frames - 1)
    for r in rows:
        if r["rule"] == rule and r["budget"] == n_rows and r["step"] >= 1 and key in r:
            sums[r["step"] - 1] += r[key]
            counts[r["step"] - 1] += 1
    np.divide(sums, counts, out=values, where=counts > 0)
    return values


def summarise(
    rows: list[dict[str, Any]],
    rules: list[str],
    budgets: list[int],
    n_frames: int,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Rows of ``summary.csv`` (see the module docstring)."""
    if n_frames < 2:
        raise ValueError("the summary needs at least 2 frames")
    rng = np.random.default_rng(seed)
    out = []
    for n_rows in budgets:
        bases = {
            b: _per_frame(rows, b, n_rows, "masked_mse", n_frames)
            for b in BASELINES
            if b in rules
        }
        for rule in rules:
            entry: dict[str, Any] = {"budget": n_rows, "rule": rule}
            for key in SUMMARY_METRICS:
                values = _per_frame(rows, rule, n_rows, key, n_frames)
                if np.all(np.isnan(values)):
                    continue
                entry[key] = float(np.nanmean(values))
                if key in INTERVAL_METRICS:
                    entry[f"{key}_low"], entry[f"{key}_high"] = bootstrap_ci(
                        (values,), np.nanmean, n_boot, rng
                    )
            entry["masked_psnr_of_mean"] = psnr(entry["masked_mse"])
            entry["max_unscanned_run"] = max(
                r["max_unscanned_run"]
                for r in rows
                if r["rule"] == rule and r["budget"] == n_rows
            )
            mse = _per_frame(rows, rule, n_rows, "masked_mse", n_frames)
            for name, base in bases.items():
                entry.update(_baseline_difference(mse, base, name, n_boot, rng))
            out.append(entry)
    return out


def _baseline_difference(
    mse: np.ndarray,
    base: np.ndarray,
    name: str,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Paired MSE difference to a baseline per frame: ``diff_<name>`` and ``rel_diff_<name>``.

    Both with bootstrap bounds (``_low``, ``_high``) over frames; the relative difference is
    ``mean(mse) / mean(base) - 1``.
    """
    diff = mse - base
    low, high = bootstrap_ci((diff,), np.mean, n_boot, rng)
    rel_low, rel_high = bootstrap_ci(
        (mse, base), lambda a, b: np.mean(a) / np.mean(b) - 1, n_boot, rng
    )
    return {
        f"diff_{name}": float(np.mean(diff)),
        f"diff_{name}_low": low,
        f"diff_{name}_high": high,
        f"rel_diff_{name}": float(np.mean(mse) / np.mean(base) - 1),
        f"rel_diff_{name}_low": rel_low,
        f"rel_diff_{name}_high": rel_high,
    }


def active_rules(rules: list[str], has_std: bool) -> list[str]:
    """Rules of the config that can run: the std rules are dropped without a std.

    Raises
    ------
    ValueError
        If a rule is unknown, repeated, or none is left.
    """
    unknown = [r for r in rules if r not in RULES]
    if unknown or len(set(rules)) != len(rules):
        raise ValueError(f"rules must be distinct entries of {RULES}, got {rules}")
    if not has_std:
        skipped = [r for r in rules if r in STD_RULES]
        if skipped:
            print(f"model has no std: skipping {', '.join(skipped)}")
        rules = [r for r in rules if r not in STD_RULES]
    if not rules:
        raise ValueError("no rule left to run")
    return rules


def panel_step(n_frames: int) -> int:
    """Frame of the panel figures: the middle of the sequence."""
    return n_frames // 2


def output_names(rules: list[str], method_label: str) -> dict[str, str]:
    """Names of the rules in the outputs: ``std_grid`` -> ``method_label``, others unchanged.

    Raises
    ------
    ValueError
        If the label is empty or the name of another rule.
    """
    others = [r for r in RULES if r != "std_grid"]
    if not method_label or method_label in others:
        raise ValueError(
            f"method_label must be a new name (not empty, not one of {others}), "
            f"got {method_label!r}"
        )
    return {rule: method_label if rule == "std_grid" else rule for rule in rules}


def save_panel_data(
    path: Path,
    step: int,
    truth: np.ndarray,
    panel: PanelData,
) -> None:
    """Write the data of the panel figures to ``panel.npz``.

    Keys: ``step`` (frame index), ``truth`` (``[H, W]``), and per budget N and name
    ``<name>_n<N>_scanned`` (``[H]`` bool), ``..._mean`` and, with a std, ``..._std``
    (``[H, W]`` float32, normalised units, std calibrated).
    """
    arrays: dict[str, np.ndarray] = {"step": np.array(step), "truth": truth}
    for (n_rows, name), (scanned, mean, std) in panel.items():
        prefix = f"{name}_n{n_rows}"
        arrays[f"{prefix}_scanned"] = scanned
        arrays[f"{prefix}_mean"] = mean.astype(np.float32)
        if std is not None:
            arrays[f"{prefix}_std"] = std.astype(np.float32)
    np.savez_compressed(path, **arrays)


def load_panel_data(path: Path) -> tuple[int, np.ndarray, PanelData]:
    """Read ``panel.npz`` (see ``save_panel_data``): step, truth and the panel entries."""
    with np.load(path) as data:
        panel: PanelData = {}
        for key in data.files:
            if not key.endswith("_scanned"):
                continue
            prefix = key[: -len("_scanned")]
            name, _, budget = prefix.rpartition("_n")
            std = data[f"{prefix}_std"] if f"{prefix}_std" in data.files else None
            panel[(int(budget), name)] = (data[key], data[f"{prefix}_mean"], std)
        return int(data["step"]), data["truth"], panel


def main(argv: list[str] | None = None) -> Path:
    """Run the scan loop simulation; returns the run directory."""
    parser = common_args(
        "Scan loop simulation (script B).", "configs/scan/simulate.yaml"
    )
    args = parser.parse_args(argv)
    config = load_scan_config(args.config, args.overrides)
    frames = sequence_frames(config["sequence"])
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    truth = load_frames(frames)
    n_frames, height = truth.shape[:2]
    inference = build_inference(config, torch.device(args.device))
    probe = inference(truth[:1], first_rows(height, 1, 0, 0)[None])[1]
    rules = active_rules([str(r) for r in config["rules"]], probe is not None)
    budgets = [int(n) for n in config["budgets"]]
    figure_budget = int(config["figure_budget"])
    if figure_budget not in budgets:
        raise ValueError(f"figure_budget {figure_budget} is not one of {budgets}")
    seed, repeats = int(config["seed"]), int(config["repeats"])
    names = output_names(rules, str(config["method_label"]))
    shown = [names[r] for r in rules]
    methods = [n for n in shown if n not in BASELINES]
    params = RuleParams.from_config(config)
    run_dir = start_run(
        args.runs_dir,
        f"scan_{sequence_name(config['sequence'])}",
        "scanning.simulate",
        config,
        inference,
        frames,
    )

    states = loop_states(rules, budgets, repeats, height, seed, names)
    rows: list[dict[str, Any]] = []
    panel: PanelData = {}
    step_shown = panel_step(n_frames)
    for t, state, mean, std in run_loop(inference, truth, states, params):
        frame = frames[t]
        rows.append(
            {
                "budget": state.n_rows,
                "rule": state.name,
                "repeat": state.repeat,
                "step": t,
                "frame": frame.number,
                "number_gap": frame.number - frames[t - 1].number if t else 0,
                "dt_seconds": (frame.time - frames[t - 1].time).total_seconds()
                if t
                else 0.0,
                **frame_metrics(truth[t], state, mean, std),
            }
        )
        if state.repeat == 0 and bool(config["save_maps"]):
            write_maps(run_dir / "maps", frame, truth[t], state, mean, std)
        if state.repeat == 0 and t == step_shown:
            panel[(state.n_rows, state.name)] = (state.history[-1], mean, std)
        if state is states[-1]:
            print(f"frame {t + 1} / {n_frames} done", flush=True)

    write_csv(run_dir / "frames.csv", rows)
    stacked: dict[str, list[np.ndarray]] = {}
    for state in states:
        stacked.setdefault(state.key, []).append(np.stack(state.history))
    histories = {key: np.stack(value) for key, value in stacked.items()}
    np.savez_compressed(run_dir / "history.npz", **histories)
    save_panel_data(run_dir / "panel.npz", step_shown, truth[step_shown], panel)
    summary = summarise(rows, shown, budgets, n_frames, int(config["bootstrap"]), seed)
    write_csv(run_dir / "summary.csv", summary)
    write_json(
        run_dir / "summary.json",
        {"rules": shown, "names": names, "budgets": budgets, "rows": summary},
    )
    save_simulate_figures(
        run_dir / "figures", truth, frames, rows, summary, histories, panel, step_shown,
        shown, methods, budgets, figure_budget,
    )  # fmt: skip
    for entry in summary:
        versus = "  ".join(
            f"vs {b} {100 * entry[f'rel_diff_{b}']:+.1f} %"
            for b in BASELINES
            if f"rel_diff_{b}" in entry
        )
        print(
            f"N = {entry['budget']:3d}  {entry['rule']:11s}  masked MSE "
            f"{entry['masked_mse']:.3e}  PSNR {entry['masked_psnr']:.2f} dB  "
            f"SSIM {entry['masked_ssim']:.3f}  {versus}"
        )
    print(f"scan loop simulation written to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
