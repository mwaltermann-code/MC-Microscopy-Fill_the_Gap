"""Figures of the scanning scripts (PNG, light background, for slides).

Colours: budgets (or rules) take fixed categorical slots in order (blue, orange, aqua, ...);
magnitudes in images use one-hue sequential maps (std blue, error orange), frames grey.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, PowerNorm

from scanning.selection import line_std

if TYPE_CHECKING:
    from scanning.frame_change import BudgetResult
    from scanning.score_check import BudgetTriples
    from scanning.sequence import Frame

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
DPI = 160

plt.rcParams.update(
    {
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "font.size": 9,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save and close a figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _select(rows: list[dict[str, Any]], **match: Any) -> list[dict[str, Any]]:
    """Rows whose entries equal all given values."""
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def _values(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    """Finite values of one column."""
    values = np.array([r.get(key, np.nan) for r in rows], dtype=np.float64)
    return values[np.isfinite(values)]


def _lag_groups(
    pairs: list[dict[str, Any]], budget: int, lags: list[int]
) -> list[tuple[str, list[dict[str, Any]]]]:
    """(label, rows) for each lag and the far pairs of one budget."""
    groups = [
        (f"lag {lag}", _select(pairs, budget=budget, kind="lag", lag=lag))
        for lag in lags
    ]
    groups.append(("far", _select(pairs, budget=budget, kind="far")))
    return [(label, rows) for label, rows in groups if rows]


def _dots_with_median(
    ax: plt.Axes, groups: list[tuple[str, list[dict[str, Any]]]], key: str, color: str
) -> None:
    """Per-pair values as small grey dots, median and quartiles in colour, per group."""
    rng = np.random.default_rng(0)
    for x, (_, rows) in enumerate(groups):
        values = _values(rows, key)
        if values.size == 0:
            continue
        jitter = rng.uniform(-0.15, 0.15, values.size)
        ax.scatter(x + jitter, values, s=8, color="#b3b3b3", linewidths=0, zorder=2)
        q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.plot([x, x], [q25, q75], color=color, linewidth=3, zorder=3)
        ax.scatter([x], [q50], s=60, color=color, edgecolors="white", zorder=4)
        ax.annotate(f"{q50:.2f}", (x + 0.22, q50), color=TEXT, va="center", fontsize=9)
    ax.set_xticks(range(len(groups)), [label for label, _ in groups])
    ax.set_xlim(-0.5, len(groups) - 0.3)


def save_argument_figure(
    path: Path,
    truth: np.ndarray,
    frames: list[Frame],
    result: BudgetResult,
    pairs: list[dict[str, Any]],
    lags: list[int],
) -> None:
    """Three panels: why the std of one frame can choose the rows of the next.

    (a) Spearman of the line-std ranking between two frames, per lag and for far pairs;
    (b) line std of frame t-1 against the true line error of frame t (lag 1, masked rows);
    (c) ``ratio_same`` and ``ratio_next`` along the sequence (lag 1).
    """
    n = result.n_rows
    masked = ~result.scanned
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    fig.suptitle(
        f"Predicted std of one frame vs the next frame ({n} of {masked.size} rows "
        "scanned, same rows every frame)",
        color=TEXT,
    )

    ax = axes[0]
    _dots_with_median(ax, _lag_groups(pairs, n, lags), "rank_spearman", SERIES[0])
    ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylabel("Spearman of row ranking by line std")
    ax.set_title("(a) Row ranking is kept from frame to frame")

    ax = axes[1]
    std_prev = line_std(result.std[:-1])[:, masked].ravel()
    error_next = np.sqrt(np.mean(np.square(truth[1:] - result.mean[:-1]), axis=-1))[
        :, masked
    ].ravel()
    ax.scatter(std_prev, error_next, s=5, alpha=0.35, color=SERIES[0], linewidths=0)
    low = max(min(std_prev.min(), error_next.min()), 1e-5)
    high = max(std_prev.max(), error_next.max())
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("error = std", (high, high), color=MUTED, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    lag1 = _select(pairs, budget=n, kind="lag", lag=1)
    same = np.median(_values(lag1, "row_spearman_same"))
    nxt = np.median(_values(lag1, "row_spearman_next"))
    ax.text(
        0.03,
        0.97,
        f"Spearman per frame pair (median)\nnext frame {nxt:.2f}, same frame {same:.2f}",
        transform=ax.transAxes,
        va="top",
        color=TEXT,
    )
    ax.set_xlabel("line std of frame t-1 (calibrated)")
    ax.set_ylabel("true line error in frame t")
    ax.set_title("(b) Std of frame t-1 predicts the error in frame t")

    ax = axes[2]
    numbers = [r["frame"] for r in lag1]
    for key, color, label in (
        ("ratio_same", SERIES[0], "same frame"),
        ("ratio_next", SERIES[1], "next frame"),
    ):
        values = [r.get(key, np.nan) for r in lag1]
        ax.plot(numbers, values, color=color, marker="o", markersize=4, label=label)
        ax.annotate(label, (numbers[-1], values[-1]), color=TEXT, xytext=(6, 0),
                    textcoords="offset points", va="center")  # fmt: skip
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("frame number")
    ax.set_ylabel("RMS error / RMS std on masked rows")
    ax.set_title("(c) Error relative to the std of frame t-1")
    _save(fig, path)


def save_metrics_vs_frame(
    path: Path,
    pairs: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    budgets: list[int],
) -> None:
    """Small multiples of the lag-1 pair metrics and the per-frame metrics, per budget."""
    panels = [
        ("pairs", "change_raw", "image change (RMS), raw"),
        ("pairs", "change_affine", "image change (RMS), after affine fit"),
        ("pairs", "std_change_rel", "relative std change"),
        ("pairs", "rank_spearman", "Spearman of line-std ranking"),
        ("pairs", "ratio_next", "ratio_next"),
        ("frames", "coverage_90", "coverage_90 (masked rows)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained", sharex=True)
    for ax, (source, key, title) in zip(axes.ravel(), panels):
        for k, n in enumerate(budgets):
            rows = (
                _select(pairs, budget=n, kind="lag", lag=1)
                if source == "pairs"
                else _select(frame_rows, budget=n)
            )
            ax.plot(
                [r["frame"] for r in rows],
                [r.get(key, np.nan) for r in rows],
                color=SERIES[k],
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=f"{n} rows",
            )
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("frame number")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Frame-to-frame metrics (lag 1) per budget", color=TEXT)
    _save(fig, path)


def save_row_rasters(
    path: Path, frames: list[Frame], result: BudgetResult, truth: np.ndarray
) -> None:
    """Rows x frames rasters of the predicted line std and the true line error."""
    masked = ~result.scanned
    std = line_std(result.std)
    error = np.sqrt(np.mean(np.square(truth - result.mean), axis=-1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, values, cmap, title in (
        (axes[0], std, "Blues", "predicted line std"),
        (axes[1], error, "Oranges", "true line error"),
    ):
        shown = np.where(masked[None], values, np.nan).T
        finite = shown[np.isfinite(shown)]
        norm = LogNorm(vmin=max(np.percentile(finite, 1), 1e-6), vmax=finite.max())
        image = ax.imshow(
            shown,
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            extent=(-0.5, len(frames) - 0.5, masked.size - 0.5, -0.5),
        )
        ax.set_facecolor("#f2f2f2")
        ax.grid(False)
        ticks = np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int)
        ax.set_xticks(ticks, [frames[t].number for t in ticks])
        ax.set_xlabel("frame number")
        ax.set_ylabel("row")
        ax.set_title(f"{title} ({result.n_rows} rows scanned: light grey)")
        fig.colorbar(image, ax=ax, shrink=0.85)
    _save(fig, path)


def save_top_overlap_vs_lag(
    path: Path,
    pairs: list[dict[str, Any]],
    summary: dict[str, Any],
    budgets: list[int],
    lags: list[int],
    top_fractions: list[float],
) -> None:
    """Median top-M overlap vs lag (and far pairs) per budget; chance level dashed."""
    fig, axes = plt.subplots(
        1, len(top_fractions), figsize=(5.5 * len(top_fractions), 4),
        layout="constrained", squeeze=False,
    )  # fmt: skip
    for ax, frac in zip(axes[0], top_fractions):
        key = f"top_overlap_{round(100 * frac)}"
        for k, n in enumerate(budgets):
            groups = _lag_groups(pairs, n, lags)
            medians = [
                np.median(v) if (v := _values(rows, key)).size else np.nan
                for _, rows in groups
            ]
            ax.plot(range(len(groups)), medians, color=SERIES[k], marker="o",
                    markersize=5, label=f"{n} rows")  # fmt: skip
            chance = summary[f"n{n}"]["chance_top_overlap"][key]
            ax.axhline(chance, color=SERIES[k], linewidth=1, linestyle="--")
        ax.set_xticks(range(len(groups)), [label for label, _ in groups])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Jaccard overlap (median)")
        ax.set_title(f"top {round(100 * frac)} % of masked rows by line std")
    axes[0, 0].legend(loc="upper right", title="dashed: chance")
    _save(fig, path)


def save_strip(
    path: Path,
    truth: np.ndarray,
    frames: list[Frame],
    result: BudgetResult,
    n_frames: int,
) -> None:
    """Frames along the sequence: truth, calibrated std and |error| (masked rows)."""
    picks = np.unique(np.linspace(0, len(frames) - 1, n_frames).astype(int))
    masked = ~result.scanned
    error = np.abs(np.clip(result.mean, 0, 1) - truth) * masked[None, :, None]
    std = result.std * masked[None, :, None]
    std_high = np.percentile(std[:, masked], 99)
    error_high = np.percentile(error[:, masked], 99)
    fig, axes = plt.subplots(
        3, len(picks), figsize=(2.6 * len(picks), 5.6), layout="constrained",
        squeeze=False,
    )  # fmt: skip
    for col, t in enumerate(picks):
        low, high = np.percentile(truth[t], [1, 99])
        for row, (image, cmap, vmin, vmax) in enumerate(
            (
                (truth[t], "gray", low, high),
                (std[t], "Blues", 0, std_high),
                (error[t], "Oranges", 0, error_high),
            )
        ):
            ax = axes[row, col]
            ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        axes[0, col].set_title(f"frame {frames[t].number}")
    for row, label in enumerate(("ground truth", "std (calibrated)", "|error|")):
        axes[row, 0].set_ylabel(label)
    fig.suptitle(f"{result.n_rows} rows scanned, same rows every frame", color=TEXT)
    _save(fig, path)


def save_frame_change_figures(
    folder: Path,
    truth: np.ndarray,
    frames: list[Frame],
    results: list[BudgetResult],
    pairs: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """All figures of the frame-change check (``scanning.frame_change``)."""
    budgets = [r.n_rows for r in results]
    lags = [int(lag) for lag in config["lags"]]
    figure_budget = int(config["figure_budget"])
    if figure_budget not in budgets:
        raise ValueError(f"figure_budget {figure_budget} is not one of {budgets}")
    main = results[budgets.index(figure_budget)]
    save_argument_figure(folder / "argument.png", truth, frames, main, pairs, lags)
    save_metrics_vs_frame(folder / "metrics_vs_frame.png", pairs, frame_rows, budgets)
    save_row_rasters(folder / "row_rasters.png", frames, main, truth)
    save_top_overlap_vs_lag(
        folder / "top_overlap_vs_lag.png",
        pairs,
        summary,
        budgets,
        lags,
        [float(f) for f in config["top_fractions"]],
    )
    save_strip(folder / "strip.png", truth, frames, main, int(config["strip_frames"]))


# --- score check -----------------------------------------------------------------------------

_MODE_LABELS = {
    "error": "observed error",
    "age": "age term c",
    "zero": "zero",
    "error_scaled": "observed error / k (in-sample)",
}


def _log_ratio(score: np.ndarray, target: np.ndarray, select: np.ndarray) -> np.ndarray:
    """log10(score / target) over selected rows with positive score and target."""
    keep = select & (target > 0) & (score > 0)
    return np.log10(score[keep] / target[keep])


def save_score_histograms(
    path: Path, results: list[BudgetTriples], summary: dict[str, Any]
) -> None:
    """Per budget: distributions of log10(score / next-frame error) for the three scores."""
    fig, axes = plt.subplots(
        1, len(results), figsize=(5 * len(results), 3.8), layout="constrained",
        squeeze=False, sharey=True,
    )  # fmt: skip
    bins = np.linspace(-2.5, 2.0, 61)
    for ax, data in zip(axes[0], results):
        age = np.broadcast_to(data.c_loo[:, None], data.target.shape)
        series = (
            ("line std, unscanned rows", data.sigma, ~data.scanned, SERIES[0]),
            ("observed error, scanned rows", data.error, data.scanned, SERIES[1]),
            ("age term c, scanned rows", age, data.scanned, SERIES[2]),
        )
        for label, score, select, color in series:
            values = _log_ratio(score, data.target, select)
            ax.hist(values, bins=bins, histtype="step", linewidth=2, color=color,
                    label=label, density=True)  # fmt: skip
            ax.axvline(np.median(values), color=color, linewidth=1, linestyle=":")
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        k = summary[f"n{data.n_rows}"]["k"]
        ax.set_title(f"{data.n_rows} rows scanned, k = {k:.2f}")
        ax.set_xlabel("log10(score / next-frame error)")
    axes[0, 0].set_ylabel("density")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Do the scores estimate the next-frame error? (0 = same scale; dotted: medians)",
        color=TEXT,
    )
    _save(fig, path)


def save_score_scatter(path: Path, data: BudgetTriples) -> None:
    """Score against the next-frame error of the same row, per kind of score (one budget)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    age = np.broadcast_to(data.c_loo[:, None], data.target.shape)
    new = data.scanned & ~data.rescanned
    panels = (
        ("line std (unscanned rows)", [(data.sigma, ~data.scanned, SERIES[0], None)]),
        (
            "observed error (scanned rows)",
            [
                (data.error, new, SERIES[1], "masked in t-1"),
                (data.error, data.rescanned, SERIES[2], "scanned in t-1 too"),
            ],
        ),
        ("age term c (scanned rows)", [(age, data.scanned, SERIES[2], None)]),
    )
    positive = data.target[data.target > 0]
    low, high = np.percentile(positive, 0.5), positive.max()
    for ax, (title, layers) in zip(axes, panels):
        for score, select, color, label in layers:
            keep = select & (data.target > 0) & (score > 0)
            ax.scatter(score[keep], data.target[keep], s=5, alpha=0.35, color=color,
                       linewidths=0, label=label)  # fmt: skip
        ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("score after frame t")
        ax.set_title(title)
        if layers[0][3] is not None:
            ax.legend(loc="upper left", markerscale=3)
    axes[0].set_ylabel("true error of the row in frame t+1 if not scanned")
    fig.suptitle(f"Scores vs next-frame error ({data.n_rows} rows scanned)", color=TEXT)
    _save(fig, path)


def save_ranking_vs_budget(path: Path, summary: dict[str, Any]) -> None:
    """Median Spearman and top-N overlap of the combined score with the target, per mode."""
    budgets = [int(name[1:]) for name in summary]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in (
        (axes[0], "overlap", "top-N overlap with the N worst rows"),
        (axes[1], "spearman", "Spearman with the next-frame error"),
    ):
        for k, mode in enumerate(("error", "age", "zero", "error_scaled")):
            values = [summary[f"n{n}"]["ranking"][f"{metric}_{mode}"] for n in budgets]
            ax.plot(budgets, values, color=SERIES[[1, 2, 0, 3][k]], marker="o",
                    markersize=5, linestyle="--" if mode == "error_scaled" else "-",
                    label=_MODE_LABELS[mode])  # fmt: skip
        ax.set_xticks(budgets)
        ax.set_xlabel("rows scanned per frame (N)")
        ax.set_title(title)
    axes[0].set_ylabel("median over frame triples")
    axes[0].legend(loc="best", title="score of scanned rows")
    _save(fig, path)


def save_score_check_figures(
    folder: Path,
    results: list[BudgetTriples],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """All figures of the score check (``scanning.score_check``)."""
    budgets = [r.n_rows for r in results]
    figure_budget = int(config["figure_budget"])
    if figure_budget not in budgets:
        raise ValueError(f"figure_budget {figure_budget} is not one of {budgets}")
    save_score_histograms(folder / "score_histograms.png", results, summary)
    save_score_scatter(
        folder / "score_scatter.png", results[budgets.index(figure_budget)]
    )
    save_ranking_vs_budget(folder / "ranking_vs_budget.png", summary)


# --- scan loop -------------------------------------------------------------------------------

BASELINE_STYLES = {"random": (MUTED, "--"), "regular": (TEXT, "--")}
METHOD_COLORS = (SERIES[6], SERIES[0], SERIES[1], SERIES[2])
"""Colours of the methods (any name other than a baseline), in the order given."""


MODEL_BASELINE_STYLES = {"random": "--", "regular": ":"}
"""Line styles of the baselines of one model (``random (<model>)``) in combined figures."""


def baseline_of(name: str) -> str | None:
    """The baseline of a name (``random`` for ``random`` and ``random (<model>)``), else None."""
    base, sep, rest = name.partition(" (")
    if base in BASELINE_STYLES and (not sep or rest.endswith(")")):
        return base
    return None


def _method_color(name: str, methods: list[str]) -> str:
    """Colour of a method by its position in ``methods``."""
    index = methods.index(name) if name in methods else 0
    return METHOD_COLORS[index % len(METHOD_COLORS)]


def _style(rule: str, methods: list[str]) -> tuple[str, str]:
    """Colour and line style: baselines fixed, methods by position.

    A baseline of one model (``random (<model>)``, combined figures of ``scanning.compare``)
    takes the colour of that model and the line style of the baseline.
    """
    base = baseline_of(rule)
    if base is None:
        return _method_color(rule, methods), "-"
    if rule == base:
        return BASELINE_STYLES[base]
    model = rule[len(base) + 2 : -1]
    return _method_color(model, methods), MODEL_BASELINE_STYLES[base]


def _percent(n_rows: int, height: int) -> float:
    """Budget as percent of the rows."""
    return 100.0 * n_rows / height


def _budget_axis(ax: plt.Axes, budgets: list[int], height: int) -> None:
    """x axis of a budget plot in percent of rows scanned."""
    ticks = [_percent(n, height) for n in budgets]
    ax.set_xticks(ticks, [f"{p:g} %" for p in ticks])
    ax.set_xlabel("rows scanned per frame (% of all rows)")


def _entries(
    summary: list[dict[str, Any]], rule: str, budgets: list[int]
) -> list[dict[str, Any]]:
    """Summary rows of one rule, in the order of the budgets."""
    return [next(e for e in summary if e["rule"] == rule and e["budget"] == n)
            for n in budgets]  # fmt: skip


def _ordered(rules: list[str], methods: list[str]) -> list[str]:
    """Baselines first (in the order of ``rules``), then the methods, as far as they were run."""
    baselines = [r for r in rules if baseline_of(r) is not None]
    return baselines + [m for m in methods if m in rules]


def _interval_line(
    ax: plt.Axes,
    x: np.ndarray,
    entries: list[dict[str, Any]],
    key: str,
    rule: str,
    methods: list[str],
) -> None:
    """Mean of a summary metric vs budget with its bootstrap interval."""
    color, style = _style(rule, methods)
    mid = np.array([e[key] for e in entries])
    err = np.array([mid - [e[f"{key}_low"] for e in entries],
                    [e[f"{key}_high"] for e in entries] - mid])  # fmt: skip
    ax.errorbar(x, mid, yerr=err, color=color, linestyle=style, marker="o", markersize=5,
                capsize=3, linewidth=1.8 if baseline_of(rule) else 2.5, label=rule)  # fmt: skip


def _figure_legend(fig: plt.Figure, ax: plt.Axes, n_items: int) -> None:
    """One legend for the whole figure, below the panels."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=n_items, fontsize=10)


def save_comparison(
    path: Path,
    summary: list[dict[str, Any]],
    methods: list[str],
    rules: list[str],
    budgets: list[int],
    height: int,
    label_note: str = "change vs regular",
) -> None:
    """The method against random and regular rows: PSNR, SSIM and MSE per budget.

    (a) PSNR and (b) SSIM on the unscanned rows vs budget (mean over frames, 95 % bootstrap
    interval); (c) mean MSE per rule as bars, the bars of the methods labelled with the paired
    change against ``regular`` ("n.s." if its 95 % interval contains 0), as given by the
    method's ``rel_diff_regular`` entries; ``label_note`` names it in the title.
    """
    shown = _ordered(rules, methods)
    pct = np.array([_percent(n, height) for n in budgets])
    span = (pct[-1] - pct[0]) or 10.0
    offsets = (np.arange(len(shown)) - (len(shown) - 1) / 2) * 0.012 * span
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), layout="constrained")
    for k, rule in enumerate(shown):
        entries = _entries(summary, rule, budgets)
        for ax, key in zip(axes[:2], ("masked_psnr", "masked_ssim")):
            _interval_line(ax, pct + offsets[k], entries, key, rule, methods)
    axes[0].set_ylabel("PSNR on unscanned rows (dB)")
    axes[0].set_title("(a) PSNR, higher is better")
    axes[1].set_ylabel("SSIM on unscanned rows")
    axes[1].set_title("(b) SSIM, higher is better")

    ax = axes[2]
    mse = {r: np.array([e["masked_mse"] for e in _entries(summary, r, budgets)])
           for r in shown}  # fmt: skip
    exponent = int(np.floor(np.log10(max(v.max() for v in mse.values()))))
    unit = 10.0**exponent
    width = 0.8 * (np.diff(pct).min() if len(pct) > 1 else 20.0) / len(shown)
    for k, rule in enumerate(shown):
        x = pct + (k - (len(shown) - 1) / 2) * width
        values = mse[rule] / unit
        ax.bar(x, values, width=0.92 * width, color=_style(rule, methods)[0],
               alpha=0.6 if baseline_of(rule) else 1.0)  # fmt: skip
        if baseline_of(rule) or "rel_diff_regular" not in summary[0]:
            continue
        for xi, value, e in zip(x, values, _entries(summary, rule, budgets)):
            low, high = e["rel_diff_regular_low"], e["rel_diff_regular_high"]
            text = f"{100 * e['rel_diff_regular']:+.0f} %"
            text += "\nn.s." if low <= 0 <= high else ""
            ax.annotate(text, (xi, value), ha="center", va="bottom", fontsize=8,
                        color=TEXT, xytext=(0, 2), textcoords="offset points")  # fmt: skip
    ax.set_ylabel(f"MSE on unscanned rows (x 1e{exponent})")
    ax.set_title(f"(c) MSE, lower is better; labels: {label_note}")
    ax.margins(y=0.12)
    for ax in axes:
        _budget_axis(ax, budgets, height)
    _figure_legend(fig, axes[0], len(shown))
    fig.suptitle(
        f"Scan loop: {', '.join(methods)} against random and regular rows "
        "(mean over frames)",
        color=TEXT,
    )
    _save(fig, path)


def _rule_mean_per_step(
    rows: list[dict[str, Any]], rule: str, n_rows: int, key: str
) -> tuple[list[int], list[float]]:
    """Steps and the mean over repeats of a metric for one rule and budget."""
    by_step: dict[int, list[float]] = {}
    for r in _select(rows, rule=rule, budget=n_rows):
        by_step.setdefault(r["step"], []).append(r[key])
    steps = sorted(by_step)
    return steps, [float(np.mean(by_step[s])) for s in steps]


def save_mse_vs_frame(
    path: Path,
    rows: list[dict[str, Any]],
    frames: list[Frame],
    rules: list[str],
    methods: list[str],
    budgets: list[int],
    height: int,
) -> None:
    """Masked MSE along the sequence (mean over repeats), one panel per budget."""
    shown = _ordered(rules, methods)
    fig, axes = plt.subplots(
        1, len(budgets), figsize=(5.2 * len(budgets), 4.6), layout="constrained",
        squeeze=False, sharey=True,
    )  # fmt: skip
    for ax, n in zip(axes[0], budgets):
        for rule in shown:
            steps, values = _rule_mean_per_step(rows, rule, n, "masked_mse")
            color, style = _style(rule, methods)
            ax.plot([frames[s].number for s in steps[1:]], values[1:], color=color,
                    linestyle=style, linewidth=1.3 if baseline_of(rule) else 1.8,
                    label=rule)  # fmt: skip
        ax.set_yscale("log")
        ax.set_xlabel("frame number")
        ax.set_title(f"{_percent(n, height):g} % of rows scanned ({n} of {height})")
    axes[0, 0].set_ylabel("MSE on unscanned rows")
    _figure_legend(fig, axes[0, 0], len(shown))
    fig.suptitle(
        "Reconstruction error along the sequence (mean over repeats)", color=TEXT
    )
    _save(fig, path)


def save_scan_history(
    path: Path,
    histories: dict[str, np.ndarray],
    rules: list[str],
    methods: list[str],
    n_rows: int,
    height: int,
) -> None:
    """Scanned rows per frame (repeat 0), one raster per rule: do the rows rotate?"""
    shown = _ordered(rules, methods)
    fig, axes = plt.subplots(
        1, len(shown), figsize=(4.2 * len(shown), 3.8), layout="constrained",
        squeeze=False, sharex=True, sharey=True,
    )  # fmt: skip
    for ax, rule in zip(axes[0], shown):
        history = histories[f"{rule}_n{n_rows}"][0]
        ax.imshow(history.T, aspect="auto", cmap="Greys", vmin=0, vmax=1,
                  interpolation="nearest")  # fmt: skip
        ax.grid(False)
        ax.set_title(rule, color=TEXT)
        ax.set_xlabel("frame index in the sequence")
    axes[0, 0].set_ylabel("row")
    fig.suptitle(
        f"Scanned rows (black) per frame, {_percent(n_rows, height):g} % of rows "
        f"({n_rows} of {height}), repeat 0",
        color=TEXT,
    )
    _save(fig, path)


def save_scan_panel(
    path: Path,
    truth: np.ndarray,
    frame: Frame,
    panel: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]],
    n_rows: int,
) -> None:
    """One frame for several rules: truth, scanned rows, reconstruction, std and |error|.

    ``panel`` holds ``(rule, scanned, mean, std)`` per row of the figure. The std and the
    |error| on the unscanned rows of all rows share one colour scale (square root, 0 to the
    largest value of any row), so the same colour means the same value in every row. Each
    row's colour bar shows that scale only up to the row's own largest std or |error|. A row
    without std (``std`` None) leaves its std panel empty.
    """
    height = truth.shape[0]
    has_std = any(std is not None for *_, std in panel)
    columns = ["ground truth", "scanned rows", "reconstruction"]
    columns += ["std (calibrated)"] if has_std else []
    columns += ["|error|"]
    fig, axes = plt.subplots(
        len(panel), len(columns) + 1, figsize=(2.9 * len(columns) + 2.2, 2.3 * len(panel)),
        layout="constrained", squeeze=False,
        gridspec_kw={"width_ratios": [1] * len(columns) + [0.05]},
    )  # fmt: skip
    errors = [np.abs(np.clip(mean, 0, 1) - truth) for _, _, mean, _ in panel]
    unscanned = [~scanned for _, scanned, _, _ in panel]
    values = [e[u] for e, u in zip(errors, unscanned)]
    values += [std[u] for (*_, std), u in zip(panel, unscanned) if std is not None]
    norm = PowerNorm(0.5, vmin=0.0, vmax=float(np.concatenate(values).max()) or 1.0)
    low_t, high_t = np.percentile(truth, [1, 99])
    for line, (rule, scanned, mean, std) in enumerate(panel):
        hide = scanned[:, None]
        images = [
            (truth, "gray", low_t, high_t),
            (np.broadcast_to(hide, truth.shape), "Greys", 0, 1),
            (np.where(hide, truth, mean), "gray", low_t, high_t),
        ]
        if has_std and std is None:
            images.append((np.zeros_like(truth), "Greys", 0, 1))
        elif has_std:
            images.append((np.where(hide, 0.0, std), "magma", None, None))
        images.append((np.where(hide, 0.0, errors[line]), "magma", None, None))
        for col, (image, cmap, vmin, vmax) in enumerate(images):
            ax = axes[line, col]
            mappable = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax,
                                 norm=norm if cmap == "magma" else None,
                                 interpolation="nearest")  # fmt: skip
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        axes[line, 0].set_ylabel(rule, color=TEXT, fontsize=11)
        if has_std and std is None:
            axes[line, 3].text(0.5, 0.5, "no std", ha="center", va="center",
                               color=MUTED, transform=axes[line, 3].transAxes)  # fmt: skip
        bar = fig.colorbar(mappable, cax=axes[line, -1])
        row_max = [float(errors[line][~scanned].max())]
        label = [f"max |error| {row_max[0]:.3f}"]
        if std is not None:
            row_max.append(float(std[~scanned].max()))
            label.append(f"max std {row_max[1]:.3f}")
        bar.ax.set_ylim(0.0, max(row_max))
        bar.set_label("\n".join(label), fontsize=8)
        bar.ax.tick_params(labelsize=7)
    for col, title in enumerate(columns):
        axes[0, col].set_title(title)
    fig.suptitle(
        f"Frame {frame.number}, {_percent(n_rows, height):g} % of rows scanned "
        f"({n_rows} of {height}). std and |error| (normalised units)",
        color=TEXT,
    )
    _save(fig, path)


def save_simulate_figures(
    folder: Path,
    truth: np.ndarray,
    frames: list[Frame],
    rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    histories: dict[str, np.ndarray],
    panel: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    panel_step: int,
    rules: list[str],
    methods: list[str],
    budgets: list[int],
    figure_budget: int,
) -> None:
    """All figures of the scan loop simulation (``scanning.simulate``).

    ``rules`` and ``methods`` are the names in the outputs. ``panel`` maps
    ``(budget, name)`` to ``(scanned, mean, std)`` of frame ``panel_step`` (repeat 0); one
    panel figure per budget.
    """
    height = truth.shape[1]
    save_comparison(folder / "comparison.png", summary, methods, rules, budgets, height)
    save_mse_vs_frame(
        folder / "mse_vs_frame.png", rows, frames, rules, methods, budgets, height
    )
    save_scan_history(
        folder / "scan_history.png", histories, rules, methods, figure_budget, height
    )
    for n in budgets:
        entries = [(rule, *panel[(n, rule)]) for rule in _ordered(rules, methods)
                   if (n, rule) in panel]  # fmt: skip
        if entries:
            save_scan_panel(
                folder / f"panel_n{n}.png", truth[panel_step], frames[panel_step],
                entries, n,
            )  # fmt: skip
