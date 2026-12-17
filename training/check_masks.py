"""Check of the target-fraction training masks before a training run.

Draws the masks of one or more training epochs exactly as ``DynamicInpaintingDataset`` does
(same seeds per image, variant and epoch; images are not read), with the ``data.target_masks``
settings of a config, and reports:

- acceptance rate (accepted masks / masks built) and time per accepted mask;
- per 10 % coverage bin: number of masks, share of masks that contain each method, share of
  pure row masks (only ``random_rows`` and/or ``regular_rows``, incl. ``keep_every``), mean
  number of tries.

Writes into a new run directory ``<runs-dir>/YYYY-MM-DD_HHMMSS_<slug>/``: ``meta.json``,
``config.yaml``, ``masks.csv`` (one row per mask), ``bins.csv`` (the per-bin table),
``summary.json`` and ``mask_histograms.jpg``. Usage::

    python -m training.check_masks --config configs/gaussian_w64_2080.yaml \
        --slug mask_check_2080 [--epochs 1] [--set k=v]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from training.config import load_config, resolve_path
from training.data import build_dataset, build_mask_sampler
from training.run_dir import collect_meta, create_run_dir, write_run_files

# isort: split
# data_pipeline and mask_sampler live in src/, which the training package puts on sys.path.
from data_pipeline import EXPECTED_SHAPE
from mask_sampler import TargetCoverageSampler

ROW_METHODS = ("random_rows", "regular_rows")
BIN_WIDTH = 0.1
# Categorical slots of the plotting palette, in fixed order (one per method).
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
)
TEXT_COLOR = "#3a3a3a"
GRID_COLOR = "#e4e4e4"

_WORKER_SAMPLER: TargetCoverageSampler | None = None


def _init_worker(section: dict[str, Any]) -> None:
    """Build the sampler once per worker process."""
    global _WORKER_SAMPLER
    _WORKER_SAMPLER = TargetCoverageSampler.from_config(section)


def _draw(seed: int) -> dict[str, Any]:
    """Draw one mask in a worker and return its record (without the mask)."""
    assert _WORKER_SAMPLER is not None
    start = time.perf_counter()
    draw = _WORKER_SAMPLER.sample(EXPECTED_SHAPE, seed)
    return {
        "seed": seed,
        "target": draw.target,
        "coverage": draw.coverage,
        "tries": draw.tries,
        "methods": "+".join(name for name, _ in draw.specs),
        "seconds": time.perf_counter() - start,
    }


def is_pure_rows(methods: str) -> bool:
    """Return True if a mask uses only full-row methods.

    Parameters
    ----------
    methods : str
        Method names joined by ``+``.

    Returns
    -------
    bool
    """
    return all(name in ROW_METHODS for name in methods.split("+"))


def bin_table(
    records: Sequence[dict[str, Any]], target: Sequence[float], methods: Sequence[str]
) -> list[dict[str, Any]]:
    """Summarise mask records per 10 % coverage bin.

    Parameters
    ----------
    records : sequence of dict
        Records with ``coverage``, ``tries`` and ``methods`` (joined by ``+``).
    target : (float, float)
        Coverage range; bins of width 0.1 start at its lower end; the upper end belongs to
        the last bin.
    methods : sequence of str
        Methods to report a share for.

    Returns
    -------
    list of dict
        Per bin: ``bin`` (label), ``low``, ``high``, ``n``, ``mean_tries``, ``pure_rows``
        and one share per method (fraction of the bin's masks containing it).
    """
    low, high = float(target[0]), float(target[1])
    n_bins = max(1, round((high - low) / BIN_WIDTH))
    edges = low + BIN_WIDTH * np.arange(n_bins + 1)
    coverage = np.array([r["coverage"] for r in records])
    index = np.clip(np.searchsorted(edges, coverage, side="right") - 1, 0, n_bins - 1)
    table = []
    for b in range(n_bins):
        members = [r for r, i in zip(records, index) if i == b]
        n = len(members)
        row: dict[str, Any] = {
            "bin": f"{100 * edges[b]:.0f}-{100 * edges[b + 1]:.0f} %",
            "low": float(edges[b]),
            "high": float(edges[b + 1]),
            "n": n,
            "mean_tries": float(np.mean([r["tries"] for r in members]))
            if n
            else float("nan"),
            "pure_rows": sum(is_pure_rows(r["methods"]) for r in members) / n
            if n
            else float("nan"),
        }
        for name in methods:
            row[name] = (
                sum(name in r["methods"].split("+") for r in members) / n
                if n
                else float("nan")
            )
        table.append(row)
    return table


def _style(ax: plt.Axes) -> None:
    """Recessive axes: light grid behind the marks, no top/right spines."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)


def plot_histograms(
    records: Sequence[dict[str, Any]],
    table: Sequence[dict[str, Any]],
    methods: Sequence[str],
    title: str,
    path: Path,
) -> None:
    """Save coverage histogram, method shares per bin and pure-row share per bin.

    Parameters
    ----------
    records : sequence of dict
        Mask records (``coverage``).
    table : sequence of dict
        Output of ``bin_table``.
    methods : sequence of str
        Methods in the table, in plotting order.
    title : str
        Figure title.
    path : Path
        Output image (JPG).
    """
    fig, axes = plt.subplots(3, 1, figsize=(9, 11), height_ratios=[1, 1.3, 0.8])
    coverage = 100 * np.array([r["coverage"] for r in records])
    low, high = 100 * table[0]["low"], 100 * table[-1]["high"]
    ax = axes[0]
    ax.hist(
        coverage,
        bins=np.arange(low, high + 1e-9, 2.0),
        color=SERIES_COLORS[0],
        edgecolor="white",
        linewidth=1.0,
    )
    ax.set_xlim(low - 5, high + 5)
    ax.set_xlabel("missing pixels (%)", color=TEXT_COLOR)
    ax.set_ylabel("masks per 2 % bin", color=TEXT_COLOR)
    ax.set_title(
        "Coverage of the accepted masks", loc="left", color=TEXT_COLOR, fontsize=11
    )
    _style(ax)

    ax = axes[1]
    x = np.arange(len(table))
    width = 0.8 / len(methods)
    for j, name in enumerate(methods):
        ax.bar(
            x - 0.4 + (j + 0.5) * width,
            [row[name] for row in table],
            width * 0.85,
            color=SERIES_COLORS[j % len(SERIES_COLORS)],
            label=name,
        )
    ax.set_xticks(x, [row["bin"] for row in table])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of masks containing the method", color=TEXT_COLOR)
    ax.set_title(
        "Methods per coverage bin (a mask can contain up to 3)",
        loc="left",
        color=TEXT_COLOR,
        fontsize=11,
    )
    ax.legend(
        ncol=len(methods),
        fontsize=8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        labelcolor=TEXT_COLOR,
    )
    _style(ax)

    ax = axes[2]
    shares = [row["pure_rows"] for row in table]
    ax.bar(x, shares, 0.5, color=SERIES_COLORS[0])
    for xi, share, row in zip(x, shares, table):
        ax.text(
            xi,
            share + 0.02,
            f"{100 * share:.0f} %  (n={row['n']})",
            ha="center",
            fontsize=8,
            color=TEXT_COLOR,
        )
    ax.set_xticks(x, [row["bin"] for row in table])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share", color=TEXT_COLOR)
    ax.set_title(
        "Pure row masks (only random_rows / regular_rows)",
        loc="left",
        color=TEXT_COLOR,
        fontsize=11,
    )
    _style(ax)

    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=130, pil_kwargs={"quality": 92})
    plt.close(fig)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write dict rows to a CSV file with the keys of the first row as header."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    """Draw the masks, print the summary and write the run directory.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (default: ``sys.argv``).

    Raises
    ------
    ValueError
        If the config has no ``data.target_masks`` section.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--slug", required=True, help="name part of the run directory")
    parser.add_argument("--epochs", type=int, default=1, help="training epochs to draw")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    sampler = build_mask_sampler(config)
    if sampler is None:
        raise ValueError("the config has no data.target_masks section")
    section = config["data"]["target_masks"]
    train_set = build_dataset(config, "train")

    run_dir = create_run_dir(resolve_path(args.runs_dir), args.slug)
    write_run_files(
        run_dir, config, collect_meta(int(config["seed"]), {"run_dir": str(run_dir)})
    )
    print(f"run directory: {run_dir}", flush=True)

    seeds, epochs = [], []
    for epoch in range(args.epochs):
        train_set.set_epoch(epoch)
        seeds += [train_set._seed(i) for i in range(len(train_set))]
        epochs += [epoch] * len(train_set)
    workers = max(1, int(config["data"]["num_workers"]))
    start = time.perf_counter()
    with Pool(workers, initializer=_init_worker, initargs=(section,)) as pool:
        records = pool.map(_draw, seeds, chunksize=16)
    wall = time.perf_counter() - start
    for record, epoch in zip(records, epochs):
        record["epoch"] = epoch

    methods = [*sampler.pool, *sampler.area_pool]
    table = bin_table(records, sampler.target, methods)
    tries = np.array([r["tries"] for r in records])
    seconds = np.array([r["seconds"] for r in records])
    summary = {
        "masks": len(records),
        "epochs": args.epochs,
        "acceptance_rate": len(records) / float(tries.sum()),
        "mean_tries": float(tries.mean()),
        "max_tries": int(tries.max()),
        "ms_per_mask_mean": 1e3 * float(seconds.mean()),
        "ms_per_mask_p95": 1e3 * float(np.quantile(seconds, 0.95)),
        "wall_seconds": wall,
        "workers": workers,
        "pure_rows_overall": float(
            np.mean([is_pure_rows(r["methods"]) for r in records])
        ),
    }
    _write_csv(run_dir / "masks.csv", records)
    _write_csv(run_dir / "bins.csv", table)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    title = (
        f"{Path(args.config).name}: {len(records)} masks ({args.epochs} epoch(s)), "
        f"acceptance {100 * summary['acceptance_rate']:.1f} %"
    )
    plot_histograms(records, table, methods, title, run_dir / "mask_histograms.jpg")

    print(
        f"{len(records)} masks in {wall:.1f} s with {workers} workers; acceptance "
        f"{100 * summary['acceptance_rate']:.1f} % (mean {summary['mean_tries']:.1f} tries, "
        f"max {summary['max_tries']}); {summary['ms_per_mask_mean']:.0f} ms per mask "
        f"(p95 {summary['ms_per_mask_p95']:.0f} ms)"
    )
    header = f"{'bin':>9} {'n':>5} {'tries':>6} {'pure rows':>9} " + " ".join(
        f"{name[:12]:>12}" for name in methods
    )
    print(header)
    for row in table:
        print(
            f"{row['bin']:>9} {row['n']:>5} {row['mean_tries']:>6.1f} {row['pure_rows']:>9.2f} "
            + " ".join(f"{row[name]:>12.2f}" for name in methods)
        )


if __name__ == "__main__":
    main()
