"""Compare scan loop runs of several models in one set of figures (results of ``scanning.simulate``).

Each model is run through ``scanning.simulate`` on the same sequence with the same budgets, seed
and repeats; its method is named by the config key ``method_label`` (e.g. ``unet``, ``edm``).
This script reads those run directories (no model, no GPU, no dataset needed) and draws the
figures of ``scanning.simulate`` with one line, bar or panel row per model:

- ``comparison.png``: PSNR and SSIM vs budget, MSE bars. The bar label of every method is its
  change against ``regular`` rows reconstructed by the same model (paired over frames, from the
  run's own ``summary.csv``).
- ``mse_vs_frame.png``: masked MSE along the sequence.
- ``scan_history.png``: scanned rows per frame of every method (the baselines once: their rows
  do not depend on the model).
- ``panel_n<N>.png``: the panel frame for every method and the baselines (needs ``panel.npz``
  in every run, written by ``scanning.simulate`` since this script exists; runs without it are
  left out of the panels).

Baselines: ``--baselines first`` (default) shows ``random`` and ``regular`` of the first run
only; ``--baselines all`` shows them for every model as ``random (<model>)`` and
``regular (<model>)``, in the model's colour (random dashed, regular dotted), because how well
random or regular rows are filled in depends on the model.

Outputs in ``<runs-dir>/<timestamp>_scan_compare_<sequence>/``: ``figures/``, ``summary.csv``
(the summaries of all runs with the shown names and a ``model`` column), ``compare.json``
(source runs, labels, baselines mode).

Usage::

    python -m scanning.compare runs/<unet scan run> runs/<edm scan run> [--baselines all]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scanning.config import sequence_name
from scanning.output import write_csv, write_json
from scanning.plots import (
    save_comparison,
    save_mse_vs_frame,
    save_scan_history,
    save_scan_panel,
)
from scanning.sequence import Frame, parse_frame_name
from scanning.simulate import BASELINES, PanelData, load_panel_data
from training.run_dir import create_run_dir

MATCHING_KEYS = ("budgets", "seed")
"""Config keys that must agree between the runs (the frames must agree as well). ``repeats``
may differ: repeat r uses the same frame-0 and baseline rows in every run, so a run with fewer
repeats (a slow model) is a subset of the loops of one with more."""


@dataclass
class ScanRun:
    """One finished run of ``scanning.simulate``.

    Attributes
    ----------
    path : Path
        Run directory.
    label : str
        Name of the model's method (``method_label`` of the run, or ``--labels``).
    config : dict
        The run's ``config.yaml``.
    frame_names : list of str
        Frame files of the sequence, in order (``meta.json``).
    rows : list of dict
        ``frames.csv``.
    summary : list of dict
        Rows of ``summary.json``.
    histories : dict
        ``history.npz``.
    panel : tuple, optional
        ``(step, truth, entries)`` from ``panel.npz``; None for a run without it.
    """

    path: Path
    label: str
    config: dict[str, Any]
    frame_names: list[str]
    rows: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    histories: dict[str, np.ndarray]
    panel: tuple[int, np.ndarray, PanelData] | None

    @property
    def method(self) -> str | None:
        """Name of the method in the run's outputs (None if the run has no std rule)."""
        names = [r["rule"] for r in self.summary]
        return (
            self.config["method_label"]
            if self.config["method_label"] in names
            else None
        )


def _number(text: str) -> int | float:
    """A CSV entry as int if it is one, else float."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def read_frames_csv(path: Path) -> list[dict[str, Any]]:
    """``frames.csv`` with numbers converted; empty entries are left out of the row."""
    with path.open(newline="") as handle:
        return [
            {k: (v if k == "rule" else _number(v)) for k, v in row.items() if v != ""}
            for row in csv.DictReader(handle)
        ]


def load_run(path: Path, label: str | None = None) -> ScanRun:
    """Read a run directory of ``scanning.simulate``.

    Raises
    ------
    FileNotFoundError
        If a required file is missing.
    """
    for name in (
        "config.yaml",
        "meta.json",
        "frames.csv",
        "summary.json",
        "history.npz",
    ):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{path} is not a scan loop run: {name} missing")
    config = yaml.safe_load((path / "config.yaml").read_text())
    meta = json.loads((path / "meta.json").read_text())
    summary = json.loads((path / "summary.json").read_text())["rows"]
    with np.load(path / "history.npz") as data:
        histories = {key: data[key] for key in data.files}
    panel_path = path / "panel.npz"
    return ScanRun(
        path=path,
        label=label or str(config["method_label"]),
        config=config,
        frame_names=list(meta["frames"]),
        rows=read_frames_csv(path / "frames.csv"),
        summary=summary,
        histories=histories,
        panel=load_panel_data(panel_path) if panel_path.is_file() else None,
    )


def check_compatible(runs: list[ScanRun]) -> None:
    """Fail unless all runs used the same frames, budgets and seed, and have distinct labels.

    Prints a note if the number of repeats differs.

    Raises
    ------
    ValueError
        On the first difference found.
    """
    first = runs[0]
    for run in runs[1:]:
        if run.frame_names != first.frame_names:
            raise ValueError(f"{run.path} used other frames than {first.path}")
        for key in MATCHING_KEYS:
            if run.config[key] != first.config[key]:
                raise ValueError(
                    f"{key} differs: {first.config[key]} in {first.path}, "
                    f"{run.config[key]} in {run.path}"
                )
    repeats = [int(run.config["repeats"]) for run in runs]
    if len(set(repeats)) > 1:
        print(f"note: repeats differ between the runs ({repeats}); means are over each "
              "run's own repeats")  # fmt: skip
    labels = [run.label for run in runs]
    if len(set(labels)) != len(labels) or any(label in BASELINES for label in labels):
        raise ValueError(
            f"model labels must be distinct and not {BASELINES}, got {labels}; "
            "set them with --labels"
        )


def shown_names(run: ScanRun, index: int, mode: str) -> dict[str, str]:
    """Names in the combined figures of the rules of one run (rules left out are not keys).

    The method gets the run's label; the baselines keep their names (first run, mode
    ``first``), get ``<baseline> (<label>)`` (mode ``all``), or are left out.
    """
    names = {}
    if run.method is not None:
        names[run.method] = run.label
    for base in BASELINES:
        if mode == "all":
            names[base] = f"{base} ({run.label})"
        elif index == 0:
            names[base] = base
    return names


def _renamed(
    entries: list[dict[str, Any]], names: dict[str, str], model: str
) -> list[dict[str, Any]]:
    """Entries of the named rules, ``rule`` replaced by the shown name, ``model`` added."""
    return [
        {**e, "rule": names[e["rule"]], "model": model}
        for e in entries
        if e["rule"] in names
    ]


@dataclass
class Combined:
    """The runs merged under their shown names.

    Attributes
    ----------
    rules : list of str
        Shown names, baselines first.
    methods : list of str
        Shown names of the methods (one per run with a std rule).
    rows, summary : list of dict
        Frame rows and summary rows of all runs.
    histories : dict
        Scan histories of the methods and of the first run's baselines.
    panels : dict
        ``(budget, name) -> (scanned, mean, std)``; empty if a run has no ``panel.npz``.
    """

    rules: list[str]
    methods: list[str]
    rows: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    histories: dict[str, np.ndarray]
    panels: PanelData


def combine(runs: list[ScanRun], mode: str) -> Combined:
    """Merge the runs for the figures (see ``shown_names``)."""
    rules: list[str] = []
    methods: list[str] = []
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    histories: dict[str, np.ndarray] = {}
    panels: PanelData = {}
    with_panels = all(run.panel is not None for run in runs)
    budgets = [int(n) for n in runs[0].config["budgets"]]
    for index, run in enumerate(runs):
        names = shown_names(run, index, mode)
        present = {r["rule"] for r in run.summary}
        names = {rule: name for rule, name in names.items() if rule in present}
        rules += [n for r, n in names.items() if r in BASELINES]
        if run.method in names:
            methods.append(names[run.method])
        rows += _renamed(run.rows, names, run.label)
        summary += _renamed(run.summary, names, run.label)
        for rule, name in names.items():
            for n in budgets:
                history_name = rule if rule in BASELINES else name
                histories[f"{history_name}_n{n}"] = run.histories[f"{rule}_n{n}"]
                if with_panels:
                    panels[(n, name)] = run.panel[2][(n, rule)]
    return Combined(rules + methods, methods, rows, summary, histories, panels)


def frames_of(names: list[str]) -> list[Frame]:
    """Frame objects (number and time from the names) for the figures."""
    out = []
    for name in names:
        number, time = parse_frame_name(name)
        out.append(Frame(path=Path(name), number=number, time=time))
    return out


def save_figures(folder: Path, runs: list[ScanRun], merged: Combined) -> None:
    """The combined figures (see the module docstring)."""
    config = runs[0].config
    budgets = [int(n) for n in config["budgets"]]
    height = runs[0].histories[next(iter(runs[0].histories))].shape[-1]
    frames = frames_of(runs[0].frame_names)
    save_comparison(
        folder / "comparison.png", merged.summary, merged.methods, merged.rules,
        budgets, height, label_note="vs regular, same model",
    )  # fmt: skip
    save_mse_vs_frame(
        folder / "mse_vs_frame.png", merged.rows, frames, merged.rules,
        merged.methods, budgets, height,
    )  # fmt: skip
    history_rules = [*BASELINES, *merged.methods]
    save_scan_history(
        folder / "scan_history.png", merged.histories, history_rules, merged.methods,
        int(config["figure_budget"]), height,
    )  # fmt: skip
    if not merged.panels:
        missing = [str(run.path) for run in runs if run.panel is None]
        print(f"no panel figures: panel.npz missing in {', '.join(missing)}")
        return
    step, truth, _ = runs[0].panel
    for n in budgets:
        entries = [(name, *merged.panels[(n, name)]) for name in merged.rules
                   if (n, name) in merged.panels]  # fmt: skip
        save_scan_panel(folder / f"panel_n{n}.png", truth, frames[step], entries, n)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(
        description="Combined figures of several scan loop runs."
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run directories of B")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="model names, one per run (default: method_label of each run)",
    )
    parser.add_argument("--baselines", choices=("first", "all"), default="first")
    parser.add_argument("--runs-dir", default="runs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Write the combined figures; returns the output directory."""
    args = parse_args(argv)
    if len(args.runs) < 2:
        raise ValueError("give at least two runs to compare")
    if args.labels is not None and len(args.labels) != len(args.runs):
        raise ValueError("give one label per run")
    labels = args.labels or [None] * len(args.runs)
    runs = [load_run(path, label) for path, label in zip(args.runs, labels)]
    check_compatible(runs)
    merged = combine(runs, args.baselines)
    sequence = sequence_name(runs[0].config["sequence"])
    out_dir = create_run_dir(args.runs_dir, f"scan_compare_{sequence}")
    save_figures(out_dir / "figures", runs, merged)
    write_csv(out_dir / "summary.csv", merged.summary)
    write_json(
        out_dir / "compare.json",
        {
            "runs": [str(run.path) for run in runs],
            "labels": [run.label for run in runs],
            "repeats": [int(run.config["repeats"]) for run in runs],
            "baselines": args.baselines,
            "shown": merged.rules,
        },
    )
    for entry in merged.summary:
        print(
            f"N = {entry['budget']:3d}  {entry['rule']:18s}  masked MSE "
            f"{entry['masked_mse']:.3e}  PSNR {entry['masked_psnr']:.2f} dB  "
            f"SSIM {entry['masked_ssim']:.3f}"
        )
    print(f"comparison written to {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
