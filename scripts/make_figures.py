"""Make every figure and table of the summary, slides and notebook from ``results/``.

Reads only ``results/`` (see ``results/MANIFEST.md``) and writes ``figures/``: each figure as
PDF and PNG with a sidecar ``<name>.md`` (script, source files, what is shown), and the
tables as Markdown. No model is run here; the example images of F1/F2 come from
``scripts/make_examples.py``.

Shared figures (summary, slides, notebook):

- F1 data and mask types; F2 reconstruction example per model; F3 PSNR vs masking level
  (test); T1 model comparison table; F4 scan comparison (masked MSE); F5 scan panel.

Notebook only:

- N1 calibration (coverage_90 vs level); N2 val-test gap; N3 frame-change check;
  N4 masked MSE per frame in the scan loop; N5 scan history; N6 training curves;
  T2 early U-Net sweep (numbers recorded by hand).

Run from the repository root:

    python -m scripts.make_figures [--only F3 F4]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

RESULTS = Path("results")
FIGURES = Path("figures")
SCRIPT = "scripts/make_figures.py"

# Colours: one per model (identity), fixed everywhere; text stays in text colours.
UNET, EDM, LINEAR = "#257de0", "#f47230", "#8a8a8a"
MODEL_COLOR = {"unet": UNET, "edm": EDM, "linear": LINEAR}
MODEL_LABEL = {
    "unet": "U-Net",
    "edm": "Diffusion (EDM)",
    "linear": "Linear interp.",
}
PATTERNS = ("regular_rows", "random_rows", "pixel_runs")
PATTERN_LABEL = {
    "regular_rows": "Regular rows",
    "random_rows": "Random rows",
    "pixel_runs": "Pixel runs",
}
RULE_LABEL = {"adaptive": "Std-guided", "regular": "Regular", "random": "Random"}
RULE_HATCH = {"adaptive": None, "regular": "////", "random": "...."}
RULE_ALPHA = {"adaptive": 1.0, "regular": 0.45, "random": 0.2}
SPLIT_LABEL = {
    "test": "Test sequence (43 frames)",
    "val": "Validation sequence (44 frames)",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
MASK_CMAP = LinearSegmentedColormap.from_list("mask", ["#ffffff", "#191919"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


# --------------------------------------------------------------------------- helpers


def save(fig: plt.Figure, name: str, sources: list[str], description: str) -> None:
    """Write ``<name>.pdf``/``.png`` and the sidecar ``<name>.md``."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)
    lines = [
        f"# {name}",
        "",
        description.strip(),
        "",
        (
            f"Made by `{SCRIPT}` (`python -m scripts.make_figures --only {name.split('_')[0]}`)"
            " from:"
        ),
        "",
        *[f"- `{s}`" for s in sources],
        "",
    ]
    (FIGURES / f"{name}.md").write_text("\n".join(lines))
    print("wrote", FIGURES / f"{name}.pdf")


def image_axis(ax: plt.Axes, title: str = "") -> None:
    """Axis for an image: no ticks, grid or spines."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, color=TEXT)


def benchmark(split: str) -> pd.DataFrame:
    """Per-condition benchmark numbers: model, pattern, percent, PSNR, SSIM, coverage_90."""
    name = "validation" if split == "val" else split
    unet = pd.read_csv(RESULTS / f"benchmark/unet_v2_{name}_comparison.csv")
    unet["model"] = unet["model"].map({"gaussian_w64_2080": "unet", "linear": "linear"})
    edm = pd.read_csv(RESULTS / "benchmark/edm_benchmark_metrics.csv")
    edm = edm[edm["split"] == name].copy()
    cols = ["model", "pattern", "percent", "PSNR", "SSIM", "coverage_90"]
    out = pd.concat([unet[cols], edm[cols]], ignore_index=True)
    out["percent"] = out["percent"].astype(int)
    return out


def scan_summary(split: str) -> pd.DataFrame:
    """Combined scan summary with columns model, rule (adaptive/regular/random), budget."""
    table = pd.read_csv(RESULTS / f"scanning/compare_{split}/summary.csv")
    table["model"] = table["model"].map({"unet": "unet", "edm": "edm"})
    table["kind"] = [
        "random"
        if r.startswith("random")
        else "regular"
        if r.startswith("regular")
        else "adaptive"
        for r in table["rule"]
    ]
    return table


# --------------------------------------------------------------------------- shared


def f1_data_masks() -> None:
    z = np.load(RESULTS / "examples/examples.npz")
    meta = json.loads((RESULTS / "examples/examples.json").read_text())
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 4.3), gridspec_kw={"wspace": 0.06})
    axes[0, 0].imshow(z["clean"], cmap="gray")
    image_axis(axes[0, 0], "SICM scan\n(test split)")
    for ax, pattern in zip(axes[0, 1:], PATTERNS):
        ax.imshow(z[f"bench_mask_{pattern}"], cmap=MASK_CMAP, vmin=0, vmax=1)
        image_axis(ax, f"Benchmark mask:\n{PATTERN_LABEL[pattern].lower()}")
    for row, (model, key) in enumerate(
        (("unet", "unet_train"), ("edm", "edm_train")), 1
    ):
        axes[row, 0].axis("off")
        axes[row, 0].text(
            0.95,
            0.5,
            f"{MODEL_LABEL[model]}\ntraining masks",
            ha="right",
            va="center",
            color=TEXT,
            fontsize=9,
            transform=axes[row, 0].transAxes,
        )
        specs = meta[f"{key}_masks"]
        for seed, ax in enumerate(axes[row, 1:]):
            ax.imshow(z[f"{key}_mask_{seed}"], cmap=MASK_CMAP, vmin=0, vmax=1)
            methods = ", ".join(m.replace("_", " ") for m in specs[seed]["methods"])
            image_axis(ax)
            ax.set_xlabel(
                f"{100 * specs[seed]['coverage']:.0f} %: {methods}",
                color=TEXT2,
                fontsize=7,
            )
    fig.text(
        0.5,
        -0.01,
        "Masks: black = missing pixels. Benchmark masks at "
        f"{meta['percent']} % missing.",
        ha="center",
        color=TEXT2,
        fontsize=8,
    )
    save(
        fig,
        "F1_data_masks",
        ["results/examples/examples.npz", "results/examples/examples.json"],
        f"""Data and mask types. Top: one SICM test scan ({meta["image"]}, 200 x 300 px) and
the three benchmark mask patterns at {meta["percent"]} % missing (benchmark v2). Middle:
three U-Net training masks (target coverage 20-80 %, 1-3 combined damage types incl. lines,
blobs and lakes). Bottom: three diffusion training masks (one pattern, 60-90 %). Masks drawn
with the training code, seeds 0-2.""",
    )


def f2_reconstruction() -> None:
    z = np.load(RESULTS / "examples/examples.npz")
    meta = json.loads((RESULTS / "examples/examples.json").read_text())
    missing = z["missing"]
    lo, hi = np.percentile(z["clean"], [0.5, 99.5])
    shown = np.where(missing, np.nan, z["damaged"])
    std_max = max(np.percentile(z[f"{m}_std"][missing], 99) for m in ("unet", "edm"))
    err_max = max(
        np.percentile(np.abs(z[f"{m}_mean"] - z["clean"])[missing], 99)
        for m in ("unet", "edm")
    )
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.2), layout="constrained")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("#d9d9d9")  # missing pixels
    axes[0, 0].imshow(z["clean"], cmap="gray", vmin=lo, vmax=hi)
    image_axis(axes[0, 0], "Ground truth")
    axes[1, 0].imshow(shown, cmap=gray, vmin=lo, vmax=hi)
    image_axis(axes[1, 0], f"Input ({meta['percent']} % missing)")
    for row, model in enumerate(("unet", "edm")):
        stats = meta["models"][model]
        axes[row, 1].imshow(z[f"{model}_mean"], cmap="gray", vmin=lo, vmax=hi)
        im_s = axes[row, 2].imshow(
            z[f"{model}_std"], cmap="magma", vmin=0, vmax=std_max
        )
        im_e = axes[row, 3].imshow(
            np.abs(z[f"{model}_mean"] - z["clean"]), cmap="magma", vmin=0, vmax=err_max
        )
        for col, title in (
            (1, f"{MODEL_LABEL[model]}: mean"),
            (2, "Std (calibrated)"),
            (3, "|Error|"),
        ):
            image_axis(axes[row, col], title)
        axes[row, 1].set_xlabel(
            f"{stats['masked_psnr_db']:.1f} dB, cov90 {stats['coverage_90']:.2f}",
            color=TEXT2,
            fontsize=7,
        )
    for im, col in ((im_s, 2), (im_e, 3)):
        bar = fig.colorbar(im, ax=axes[:, col], shrink=0.8)
        bar.ax.tick_params(labelsize=6)
        bar.outline.set_visible(False)
    save(
        fig,
        "F2_reconstruction_example",
        ["results/examples/examples.npz", "results/examples/examples.json"],
        f"""Reconstruction of one test scan ({meta["image"]}) with
{PATTERN_LABEL[meta["pattern"]].lower()} at {meta["percent"]} % missing (benchmark v2). Rows:
U-Net (one forward pass, std scale {meta["models"]["unet"]["std_scale"]:.3f}) and diffusion
model (mean and std of 32 samples, std scale {meta["models"]["edm"]["std_scale"]:.3f}).
Std and |error| share one colour scale per column (normalised units, 99th percentile as
maximum). Below the means: masked PSNR and the share of missing pixels with
|error| <= 1.645 std on this image only; benchmark averages are in F3 and N1.""",
    )


def f3_psnr(split: str = "test", name: str = "F3_psnr_vs_masking") -> None:
    data = benchmark(split)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, pattern in zip(axes, PATTERNS):
        for model, marker in (("linear", "s"), ("edm", "^"), ("unet", "o")):
            d = data[(data["model"] == model) & (data["pattern"] == pattern)]
            d = d.sort_values("percent")
            ax.plot(
                d["percent"],
                d["PSNR"],
                color=MODEL_COLOR[model],
                marker=marker,
                markersize=4.5,
                label=MODEL_LABEL[model],
                linestyle="--" if model == "linear" else "-",
            )
            if model == "edm":  # 70/80 %: separately generated mask set
                extra = d[d["percent"].isin([70, 80])]
                ax.plot(
                    extra["percent"],
                    extra["PSNR"],
                    linestyle="none",
                    marker=marker,
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgecolor=EDM,
                )
        ax.set_title(PATTERN_LABEL[pattern], color=TEXT)
        ax.set_xlabel("Missing pixels (%)")
        ax.set_xticks(range(10, 100, 20))
    axes[0].set_ylabel(f"Masked PSNR (dB), {split}")
    axes[0].legend(frameon=False, loc="lower left")
    save(
        fig,
        name,
        [
            (
                f"results/benchmark/unet_v2_{'validation' if split == 'val' else split}"
                "_comparison.csv"
            ),
            "results/benchmark/edm_benchmark_metrics.csv",
        ],
        f"""Masked PSNR on the benchmark {split} split (52 images per point) vs share of
missing pixels, per mask pattern. U-Net and linear interpolation: benchmark v2 (10-90 %).
Diffusion model: evaluated at 20/40/60/90 % (the same masks and targets as these benchmark
v2 levels) and at 70/80 %; the other levels were not run because sampling is slow. 70/80 %
(open markers): a separately generated mask set with the same patterns; whether it equals the
benchmark v2 masks at these levels was not checked. The models differ in training data and
setup (table T1).""",
    )


def t1_models() -> None:
    unet_time = json.loads((RESULTS / "benchmark/unet_inference_time.json").read_text())
    edm_time = json.loads((RESULTS / "benchmark/edm_runtime_test.json").read_text())
    weights = json.loads((RESULTS / "weights.json").read_text())
    unet_cal = json.loads((RESULTS / "benchmark/unet_calibration.json").read_text())
    edm_cal = json.loads((RESULTS / "benchmark/edm_calibration.json").read_text())
    test = benchmark("test")
    shared = test[test["percent"].isin([20, 40, 60, 90])]
    psnr = shared.groupby("model")["PSNR"].mean()
    ssim = shared.groupby("model")["SSIM"].mean()
    edm_runs = ["edm-width64-bs16", "edm-w64-ema999-60k", "edm-w64-mask60-90"]
    edm_hours = (
        sum(
            json.loads((RESULTS / f"training/{r}/run_summary.json").read_text())[
                "elapsed_seconds"
            ]
            for r in edm_runs
        )
        / 3600
    )
    unet_epochs = pd.read_csv(RESULTS / "training/unet_w64_2080/metrics.csv")
    unet_hours = unet_epochs["epoch_time_s"].sum() / 3600
    batch8 = next(
        r
        for r in unet_time["results"]
        if r["batch_size"] == 8 and r["device_type"] == "cuda"
    )
    unet_ms = 1000 * batch8["mean_seconds_per_image"]
    rows = [
        ("Model", "U-Net", "Diffusion (EDM)"),
        (
            "Output",
            "mean + std in one forward pass",
            "mean + std of 32 samples (24 steps)",
        ),
        (
            "Parameters",
            f"{weights['unet']['parameters'] / 1e6:.1f} M",
            f"{weights['edm']['parameters'] / 1e6:.1f} M",
        ),
        (
            "Training masks",
            (
                "20-80 %, 1-3 combined types (rows, pixel runs, lines; "
                "blobs, lakes from 50 %)"
            ),
            "5-50 % challenge masks, then fine-tuned at 60-90 %, one pattern (rows, pixel runs)",
        ),
        (
            "Training",
            f"150 epochs, {unet_hours:.1f} h, RTX 3090",
            f"3 runs, 90k updates, ~{edm_hours:.1f} h, RTX PRO 6000 Blackwell",
        ),
        ("Checkpoint", "last epoch", "best on validation at 60/90 % (update 28000)"),
        (
            "Std calibration (scale)",
            f"{unet_cal['scale']:.2f}",
            f"{edm_cal['scale']:.2f}",
        ),
        (
            "Inference per image",
            f"{unet_ms:.1f} ms (batch 8, RTX 3090)",
            f"{edm_time['mean_seconds_per_image']:.2f} s (batch 8, RTX PRO 6000)",
        ),
        (
            "Test PSNR / SSIM, 12 shared conditions",
            f"{psnr['unet']:.2f} dB / {ssim['unet']:.3f}",
            f"{psnr['edm']:.2f} dB / {ssim['edm']:.3f}",
        ),
    ]
    lines = ["# T1_models", "", "| " + " | ".join(rows[0]) + " |", "|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    lines += [
        "",
        (
            f"Made by `{SCRIPT}` from `results/weights.json`, `results/benchmark/` "
            "(inference times, calibration, comparison CSVs) and `results/training/`. "
            "Shared conditions: 3 patterns x 20/40/60/90 % of the benchmark test split; linear "
            f"interpolation: {psnr['linear']:.2f} dB / {ssim['linear']:.3f}. EDM training time "
            "is the sum of the three runs' `elapsed_seconds`."
        ),
        "",
    ]
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "T1_models.md").write_text("\n".join(lines))
    print("wrote", FIGURES / "T1_models.md")


def f4_scan() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    width = 0.13
    order = [(m, k) for m in ("unet", "edm") for k in ("adaptive", "regular", "random")]
    for ax, split in zip(axes, ("test", "val")):
        table = scan_summary(split)
        budgets = sorted(table["budget"].unique())
        for i, (model, kind) in enumerate(order):
            d = table[(table["model"] == model) & (table["kind"] == kind)]
            d = d.set_index("budget").loc[budgets]
            x = np.arange(len(budgets)) + (i - 2.5) * (width + 0.015)
            ax.bar(
                x,
                d["masked_mse"],
                width,
                color=MODEL_COLOR[model],
                alpha=RULE_ALPHA[kind],
                hatch=RULE_HATCH[kind],
                edgecolor=MODEL_COLOR[model],
                linewidth=0.8,
            )
            ax.errorbar(
                x,
                d["masked_mse"],
                yerr=[
                    d["masked_mse"] - d["masked_mse_low"],
                    d["masked_mse_high"] - d["masked_mse"],
                ],
                fmt="none",
                ecolor=TEXT,
                elinewidth=0.8,
                capsize=1.5,
            )
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f"{b} rows\n({100 * b / 200:g} %)" for b in budgets])
        ax.set_yscale("log")
        ax.set_title(SPLIT_LABEL[split], color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Masked MSE (normalised$^2$, log)")
    handles = [
        Patch(facecolor=MODEL_COLOR[m], edgecolor=MODEL_COLOR[m], label=MODEL_LABEL[m])
        for m in ("unet", "edm")
    ]
    handles += [
        Patch(
            facecolor="white",
            edgecolor=TEXT2,
            hatch=RULE_HATCH[k],
            alpha=1.0,
            label=RULE_LABEL[k],
        )
        for k in ("adaptive", "regular", "random")
    ]
    handles[2] = Patch(facecolor=TEXT2, edgecolor=TEXT2, label=RULE_LABEL["adaptive"])
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.1),
    )
    save(
        fig,
        "F4_scan_comparison",
        [
            "results/scanning/compare_test/summary.csv",
            "results/scanning/compare_val/summary.csv",
        ],
        """Scan-loop simulation on two frame sequences (test: 43 frames, val: 44 frames).
Per frame only N of 200 rows are scanned; the model reconstructs the rest. Masked MSE on the
unscanned rows, mean over frames and 3 repeats, 95 % bootstrap intervals over frames. Each
model is run with three row-selection rules: std-guided (half the rows on a shifting regular
grid, the other half at the rows with the highest decayed std; rule chosen on the val
sequence), regular grid and random rows. Lower is better; log scale.""",
    )


def f5_panel() -> None:
    budget = 75
    u = np.load(RESULTS / "scanning/unet_test/panel.npz")
    e = np.load(RESULTS / "scanning/edm_test/panel.npz")
    truth = u["truth"]
    lo, hi = np.percentile(truth, [0.5, 99.5])
    columns = [
        ("U-Net, std-guided", u, "unet"),
        ("U-Net, regular", u, "regular"),
        ("EDM, std-guided", e, "edm"),
        ("EDM, regular", e, "regular"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 2.7), layout="constrained")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("#d9d9d9")  # unscanned rows
    axes[0, 0].imshow(truth, cmap="gray", vmin=lo, vmax=hi)
    image_axis(axes[0, 0], "Ground truth")
    axes[0, 0].set_xlabel(f"test frame {int(u['step'])}", color=TEXT2, fontsize=7)
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        f"{budget} of 200 rows\nscanned (37.5 %)\n\ntop: scanned rows\n"
        "(grey = not scanned)\nbottom: reconstruction",
        ha="center",
        va="center",
        fontsize=7,
        color=TEXT2,
        transform=axes[1, 0].transAxes,
    )
    for col, (title, z, key) in enumerate(columns, 1):
        scanned = z[f"{key}_n{budget}_scanned"].astype(bool)
        mean = z[f"{key}_n{budget}_mean"]
        axes[0, col].imshow(
            np.where(scanned[:, None], truth, np.nan), cmap=gray, vmin=lo, vmax=hi
        )
        image_axis(axes[0, col], title)
        axes[1, col].imshow(mean, cmap="gray", vmin=lo, vmax=hi)
        image_axis(axes[1, col])
        mse = float(np.mean((mean - truth)[~scanned] ** 2))
        axes[1, col].set_xlabel(
            f"masked PSNR {10 * np.log10(1 / mse):.1f} dB", color=TEXT2, fontsize=7
        )
    save(
        fig,
        "F5_scan_panel",
        ["results/scanning/unet_test/panel.npz", "results/scanning/edm_test/panel.npz"],
        f"""One frame of the test sequence in the scan-loop simulation at {budget} of 200
rows (repeat 0). Top: rows the rule scanned in this frame (grey = not scanned); bottom: the model's
reconstruction from those rows. The std-guided rule places half its rows on a shifting grid
and the rest where the model's std (decayed after each scan) is highest. PSNR on the
unscanned rows of this frame only; averages over all frames are in F4.""",
    )


# --------------------------------------------------------------------------- notebook


def n1_calibration() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    data = benchmark("test")
    for ax, pattern in zip(axes, PATTERNS):
        for model, marker in (("edm", "^"), ("unet", "o")):
            d = data[(data["model"] == model) & (data["pattern"] == pattern)]
            d = d.sort_values("percent")
            ax.plot(
                d["percent"],
                d["coverage_90"],
                color=MODEL_COLOR[model],
                marker=marker,
                markersize=4.5,
                label=MODEL_LABEL[model],
            )
            if model == "edm":  # 70/80 %: separately generated mask set
                extra = d[d["percent"].isin([70, 80])]
                ax.plot(
                    extra["percent"],
                    extra["coverage_90"],
                    linestyle="none",
                    marker=marker,
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgecolor=EDM,
                )
        ax.axhline(0.9, color=TEXT2, linewidth=1, linestyle=":")
        ax.set_title(PATTERN_LABEL[pattern], color=TEXT)
        ax.set_xlabel("Missing pixels (%)")
    axes[0].set_ylabel("coverage_90 (test)")
    axes[0].legend(frameon=False, loc="lower left")
    save(
        fig,
        "N1_calibration",
        [
            "results/benchmark/unet_v2_test_comparison.csv",
            "results/benchmark/edm_benchmark_metrics.csv",
        ],
        """Share of missing pixels whose error lies within the calibrated 90 % interval
(|error| <= 1.645 std), benchmark test split. Target 0.9 (dotted). Each model's std is
scaled by one factor fitted on its validation split. Diffusion 70/80 % (open markers): a separately
generated mask set with the same patterns.""",
    )


def n2_val_test() -> None:
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    val, test = benchmark("val"), benchmark("test")
    keys = ["model", "pattern", "percent"]
    gap = val.merge(test, on=keys, suffixes=("_val", "_test"))
    gap["gap"] = gap["PSNR_val"] - gap["PSNR_test"]
    for model, marker in (("linear", "s"), ("edm", "^"), ("unet", "o")):
        d = gap[gap["model"] == model].groupby("percent")["gap"].mean()
        ax.plot(
            d.index,
            d.values,
            color=MODEL_COLOR[model],
            marker=marker,
            markersize=4.5,
            label=MODEL_LABEL[model],
            linestyle="--" if model == "linear" else "-",
        )
    ax.set_xlabel("Missing pixels (%)")
    ax.set_ylabel("PSNR val - test (dB)")
    ax.legend(frameon=False)
    save(
        fig,
        "N2_val_test_gap",
        [
            "results/benchmark/unet_v2_validation_comparison.csv",
            "results/benchmark/unet_v2_test_comparison.csv",
            "results/benchmark/edm_benchmark_metrics.csv",
        ],
        """Masked PSNR on the validation split minus the test split, mean over the three
mask patterns. U-Net (6.8-7.3 dB) and linear interpolation (5.3-6.7 dB) have a similar gap at
every level, so for them it comes mostly from the images of the two splits. The diffusion
model's gap falls from 7.1 dB at 20 % to 2.8 dB at 90 % (70/80 %: a separately generated
mask set); the cause is not known.""",
    )


def n3_frame_change() -> None:
    lags = ["lag1", "lag2", "lag3", "far"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for split, marker in (("test", "o"), ("val", "s")):
        s = json.loads((RESULTS / f"frame_change/{split}/summary.json").read_text())[
            "n75"
        ]
        for ax, key in zip(axes, ("rank_spearman", "ratio_next")):
            med = [s[k][key]["median"] for k in lags]
            low = [s[k][key]["q25"] for k in lags]
            high = [s[k][key]["q75"] for k in lags]
            x = np.arange(len(lags)) + (0.06 if split == "val" else -0.06)
            ax.errorbar(
                x,
                med,
                yerr=[np.subtract(med, low), np.subtract(high, med)],
                color=UNET,
                marker=marker,
                markersize=5,
                linestyle="-",
                alpha=1.0 if split == "test" else 0.5,
                capsize=2,
                label=f"{split} sequence",
            )
    axes[0].set_ylabel("Spearman of row std,\nframe t vs t+lag")
    axes[1].set_ylabel("|next-frame error| / std\n(row RMS)")
    axes[1].axhline(1.0, color=TEXT2, linewidth=1, linestyle=":")
    for ax in axes:
        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels(["1", "2", "3", "far (>=15)"])
        ax.set_xlabel("Frame distance")
    axes[0].legend(frameon=False)
    save(
        fig,
        "N3_frame_change",
        [
            "results/frame_change/test/summary.json",
            "results/frame_change/val/summary.json",
        ],
        """Frame-change check (U-Net, 75 rows scanned; median and interquartile range over
frame pairs). Left: rank correlation of the per-row std between a frame and a later frame:
0.92 (test) / 0.91 (val) for neighbouring frames, 0.72-0.74 for frames at least 15 apart, so
the std map of the last frame is a usable guide for the next. Right: next frame's row error
over the current std: 1.5 (test) / 1.9 (val) at lag 1, so the std underestimates the error
of the next frame (1.45-1.9 over the budgets 50/75/100).""",
    )


def n4_per_frame() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, model in zip(axes, ("unet", "edm")):
        frames = pd.read_csv(RESULTS / f"scanning/{model}_test/frames.csv")
        frames = frames[frames["budget"] == 75]
        for rule in frames["rule"].unique():
            kind = (
                "random"
                if rule == "random"
                else "regular"
                if rule == "regular"
                else "adaptive"
            )
            d = frames[frames["rule"] == rule].groupby("step")["masked_mse"].mean()
            ax.plot(
                d.index,
                d.values,
                color=MODEL_COLOR[model],
                alpha=RULE_ALPHA[kind] if kind != "random" else 0.35,
                linestyle={"adaptive": "-", "regular": "--", "random": ":"}[kind],
                label=RULE_LABEL[kind],
                linewidth=1.5,
            )
        ax.set_yscale("log")
        ax.set_title(f"{MODEL_LABEL[model]}, test, 75 rows", color=TEXT)
        ax.set_xlabel("Frame (step in the sequence)")
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Masked MSE (mean of 3 repeats)")
    save(
        fig,
        "N4_scan_per_frame",
        [
            "results/scanning/unet_test/frames.csv",
            "results/scanning/edm_test/frames.csv",
        ],
        """Masked MSE per frame of the test sequence at 75 rows, mean of the 3 repeats.
Frame 0 is scanned the same way for all rules.""",
    )


def n5_history() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    u = np.load(RESULTS / "scanning/unet_test/history.npz")
    e = np.load(RESULTS / "scanning/edm_test/history.npz")
    for ax, (title, z, key, color) in zip(
        axes,
        (
            ("U-Net, std-guided", u, "unet_n75", UNET),
            ("EDM, std-guided", e, "edm_n75", EDM),
            ("Regular grid", u, "regular_n75", TEXT2),
        ),
    ):
        cmap = LinearSegmentedColormap.from_list("h", ["#ffffff", color])
        ax.imshow(z[key][0].T > 0, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(title, color=TEXT)
        ax.set_xlabel("Frame")
        ax.grid(False)
    axes[0].set_ylabel("Row")
    save(
        fig,
        "N5_scan_history",
        [
            "results/scanning/unet_test/history.npz",
            "results/scanning/edm_test/history.npz",
        ],
        """Rows scanned per frame (coloured) on the test sequence at 75 rows, repeat 0.
The std-guided rule mixes a shifting grid with rows where the std is high.""",
    )


def n6_training() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    m = pd.read_csv(RESULTS / "training/unet_w64_2080/metrics.csv")
    axes[0].plot(m["epoch"], m["val_psnr"], color=UNET)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val masked PSNR (dB)")
    axes[0].set_title("U-Net (val set at 20-80 % masks)", color=TEXT)
    # The fine-tune counts its updates from 0 again; shift it behind the 60k updates before it.
    for run, label, alpha, shift in (
        ("edm-width64-bs16", "5-50 % masks, EMA 0.9999", 0.35, 0),
        ("edm-w64-ema999-60k", "continued, EMA 0.999", 0.6, 0),
        ("edm-w64-mask60-90", "fine-tune at 60-90 % (final)", 1.0, 60000),
    ):
        h = pd.read_csv(RESULTS / f"training/{run}/validation_history.csv")
        axes[1].plot(
            h["update"] + shift, h["PSNR"], color=EDM, alpha=alpha, label=label
        )
    axes[1].set_xlabel("Update (cumulative over the three stages)")
    axes[1].set_ylabel("Val masked PSNR (dB)")
    axes[1].set_title("Diffusion (each run's own val set)", color=TEXT)
    axes[1].legend(frameon=False, fontsize=7)
    save(
        fig,
        "N6_training_curves",
        [
            "results/training/unet_w64_2080/metrics.csv",
            "results/training/edm-*/validation_history.csv",
        ],
        """Validation PSNR during training. U-Net: fixed val set with 20-80 % masks,
every epoch. Diffusion: three chained runs (5-50 % masks, resumed run, fine-tune at
60-90 % evaluated on benchmark v1 validation at 60/90 %); the validation sets differ
between the runs, so values are comparable only within a run.""",
    )


def t2_sweep() -> None:
    table = pd.read_csv(RESULTS / "training/unet_early_sweep.csv", comment="#")
    header = "| " + " | ".join(table.columns) + " |"
    lines = ["# T2_unet_early_sweep", "", header, "|" + "---|" * len(table.columns)]
    lines += [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in table.itertuples(index=False)
    ]
    lines += [
        "",
        (
            f"Made by `{SCRIPT}` from `results/training/unet_early_sweep.csv` (numbers "
            "recorded by hand from the sweep's summary, which was not kept; config "
            "`configs/sweeps/early_sweep.yaml`). Early sweep at 5-50 % masks, not the "
            "final model."
        ),
        "",
    ]
    (FIGURES / "T2_unet_early_sweep.md").write_text("\n".join(lines))
    print("wrote", FIGURES / "T2_unet_early_sweep.md")


MAKERS: dict[str, Callable[[], None]] = {
    "F1": f1_data_masks,
    "F2": f2_reconstruction,
    "F3": f3_psnr,
    "T1": t1_models,
    "F4": f4_scan,
    "F5": f5_panel,
    "N1": n1_calibration,
    "N2": n2_val_test,
    "N3": n3_frame_change,
    "N4": n4_per_frame,
    "N5": n5_history,
    "N6": n6_training,
    "T2": t2_sweep,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="*", choices=sorted(MAKERS), default=None)
    args = parser.parse_args(argv)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for key in args.only or MAKERS:
        MAKERS[key]()


if __name__ == "__main__":
    main()
