"""Run a queue of training runs (a sweep) one after another and summarise them.

A plan file (YAML, see ``configs/sweeps/early_sweep.yaml``) names a base config, a parent folder for
the runs and a list of run entries. Each entry has a ``name`` and ``set`` (overrides as for
``training.train --set``); an optional ``grid`` expands it into the Cartesian product of its
axes. An axis maps a tag to a list of overrides; the run name is the entry name plus the tags::

    - name: A2_mean
      set: [model.mode=mean]
      grid:
        - {w32: [model.channels=[32,64,128,256], model.bottleneck=256], w48: [...]}
        - {lr1e-4: [optim.lr=1.0e-4], lr1e-3: [optim.lr=1.0e-3]}

gives ``A2_mean_w32_lr1e-4``, ``A2_mean_w32_lr1e-3``, ``A2_mean_w48_lr1e-4``, ...

Before anything runs, every run's config is resolved and validated, so a typo stops the sweep
at once and not hours later. Runs are trained one at a time in plan order (the GPU is the
bottleneck, so parallel runs would not finish sooner), each as a ``training.train`` subprocess
whose output goes to ``<runs_dir>/logs/<name>.log``. A run counts as done when its directory
``<runs_dir>/<timestamp>_<name>/`` has all epochs in ``metrics.csv`` and ``figures/curves.jpg``;
done runs are skipped, so a stopped sweep continues where it stopped. A failed run is reported
and the sweep goes on. After every run ``<runs_dir>/summary.csv`` is rewritten: one row per run
with its status, the metrics of its best epoch (lowest ``val_mse``) and its timing.

Usage::

    python -m training.sweep --plan configs/sweeps/early_sweep.yaml           # run the sweep
    python -m training.sweep --plan configs/sweeps/early_sweep.yaml --list    # check, show status
    python -m training.sweep --plan configs/sweeps/early_sweep.yaml --summary # only summary.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from training import REPO_ROOT
from training.config import load_config, resolve_path

_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
_RUN_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}_(?P<name>[A-Za-z0-9_-]+)$")
SUMMARY_METRICS = (
    "val_mse",
    "val_psnr",
    "val_coverage_90",
    "val_rmse_std_ratio",
    "val_spread_share",
    "val_mse_post",
    "val_mse_prior_single",
    "val_kl",
)


@dataclass
class Run:
    """One planned training run.

    Attributes
    ----------
    name : str
        Unique name; also the slug of the run directory.
    overrides : list of str
        ``--set`` entries (plan-wide ones first).
    epochs : int
        Epochs in the resolved config.
    """

    name: str
    overrides: list[str]
    epochs: int


@dataclass
class Plan:
    """A loaded sweep plan.

    Attributes
    ----------
    config : Path
        Base config.
    runs_dir : Path
        Parent folder of the run directories, the logs and ``summary.csv``.
    train_args : list of str
        Extra command-line arguments for every ``training.train`` call.
    runs : list of Run
        Runs in plan order.
    """

    config: Path
    runs_dir: Path
    train_args: list[str]
    runs: list[Run]


def _as_list(value: Any, what: str) -> list[str]:
    """Return ``value`` as a list of strings; None gives an empty list."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{what} must be a list of strings, got {value!r}")
    return list(value)


def expand_entry(entry: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Expand one plan entry (with optional ``grid``) into ``(name, overrides)`` pairs.

    Parameters
    ----------
    entry : dict
        ``name``, optional ``set`` and optional ``grid`` (list of axes, each a mapping from
        tag to a list of overrides).

    Returns
    -------
    list of (str, list of str)
        Runs in grid order (last axis varies fastest).

    Raises
    ------
    ValueError
        If the entry is malformed.
    """
    if not isinstance(entry, dict) or "name" not in entry:
        raise ValueError(f"plan entry needs a 'name': {entry!r}")
    name = str(entry["name"])
    base = _as_list(entry.get("set"), f"{name}: set")
    unknown = set(entry) - {"name", "set", "grid"}
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)}")
    axes = entry.get("grid") or []
    if not isinstance(axes, list) or not all(isinstance(a, dict) and a for a in axes):
        raise ValueError(f"{name}: grid must be a list of non-empty mappings")
    runs = []
    for combo in itertools.product(*(list(axis.items()) for axis in axes)):
        tags = [str(tag) for tag, _ in combo]
        overrides = list(base)
        for tag, values in combo:
            overrides += _as_list(values, f"{name}: grid tag {tag}")
        runs.append(("_".join([name, *tags]), overrides))
    return runs


def load_plan(path: str | Path) -> Plan:
    """Load a plan, expand its grids and validate every run's config.

    Parameters
    ----------
    path : str or Path
        Plan YAML.

    Returns
    -------
    Plan
        The plan with resolved paths.

    Raises
    ------
    FileNotFoundError
        If the plan or the base config does not exist.
    ValueError, KeyError, TypeError
        If the plan is malformed, a name is invalid or repeated, or a run's config is invalid.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"plan not found: {path}")
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or not isinstance(raw.get("runs"), list):
        raise TypeError(f"{path}: needs 'config', 'runs_dir' and a list 'runs'")
    unknown = set(raw) - {"config", "runs_dir", "set", "train_args", "runs"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    config = resolve_path(raw["config"])
    common = _as_list(raw.get("set"), "set")
    runs: list[Run] = []
    for entry in raw["runs"]:
        for name, overrides in expand_entry(entry):
            if not _NAME.match(name):
                raise ValueError(
                    f"run name may contain only letters, digits, '_' and '-': {name!r}"
                )
            if any(run.name == name for run in runs):
                raise ValueError(f"run name used twice: {name!r}")
            resolved = load_config(config, common + overrides)
            runs.append(Run(name, common + overrides, int(resolved["optim"]["epochs"])))
    return Plan(
        config=config,
        runs_dir=resolve_path(raw["runs_dir"]),
        train_args=_as_list(raw.get("train_args"), "train_args"),
        runs=runs,
    )


def read_metrics(run_dir: Path) -> list[dict[str, str]]:
    """Rows of a run's ``metrics.csv`` (empty if missing)."""
    path = run_dir / "metrics.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def is_complete(run_dir: Path, epochs: int) -> bool:
    """Whether a run directory holds a finished training of ``epochs`` epochs.

    Parameters
    ----------
    run_dir : Path
        Run directory.
    epochs : int
        Planned epochs.

    Returns
    -------
    bool
        True if ``metrics.csv`` reaches the last epoch and the final curves exist.
    """
    rows = read_metrics(run_dir)
    return (
        bool(rows)
        and int(rows[-1]["epoch"]) == epochs
        and (run_dir / "figures" / "curves.jpg").is_file()
    )


def find_run_dirs(runs_dir: Path, name: str) -> list[Path]:
    """Run directories of ``name`` in ``runs_dir``, oldest first."""
    if not runs_dir.is_dir():
        return []
    found = []
    for path in runs_dir.iterdir():
        match = _RUN_DIR.match(path.name)
        if path.is_dir() and match and match["name"] == name:
            found.append(path)
    return sorted(found)


def run_status(plan: Plan, run: Run) -> tuple[str, Path | None]:
    """Status of a planned run and its newest relevant directory.

    Returns
    -------
    status : {"done", "incomplete", "missing"}
        ``done`` if any directory is complete (the newest complete one is returned);
        ``incomplete`` if directories exist but none is complete (the newest is returned).
    run_dir : Path or None
        The directory, None if missing.
    """
    dirs = find_run_dirs(plan.runs_dir, run.name)
    complete = [d for d in dirs if is_complete(d, run.epochs)]
    if complete:
        return "done", complete[-1]
    if dirs:
        return "incomplete", dirs[-1]
    return "missing", None


def summary_row(plan: Plan, run: Run, failed: set[str]) -> dict[str, Any]:
    """One row of ``summary.csv``: status, best-epoch metrics and timing of a run.

    Parameters
    ----------
    plan : Plan
        The plan.
    run : Run
        The run.
    failed : set of str
        Names of runs that failed in this sweep process.

    Returns
    -------
    dict
        Column values; metrics missing in the run's mode are left empty.
    """
    status, run_dir = run_status(plan, run)
    if status != "done" and run.name in failed:
        status = "failed"
    row: dict[str, Any] = {
        "name": run.name,
        "status": status,
        "epochs_planned": run.epochs,
        "overrides": " ".join(run.overrides),
        "run_dir": "" if run_dir is None else run_dir.name,
    }
    rows = read_metrics(run_dir) if run_dir is not None else []
    if rows:
        best = min(rows, key=lambda r: float(r["val_mse"]))
        row["epochs_done"] = int(rows[-1]["epoch"])
        row["best_epoch"] = int(best["epoch"])
        for key in SUMMARY_METRICS:
            row[key] = best.get(key, "")
        row["last_val_mse"] = rows[-1]["val_mse"]
        times = [float(r["epoch_time_s"]) for r in rows]
        row["epoch_time_s"] = round(sum(times) / len(times), 1)
        row["train_minutes"] = round(sum(times) / 60, 1)
    return row


SUMMARY_COLUMNS = (
    "name",
    "status",
    "epochs_planned",
    "epochs_done",
    "best_epoch",
    *SUMMARY_METRICS,
    "last_val_mse",
    "epoch_time_s",
    "train_minutes",
    "run_dir",
    "overrides",
)


def write_summary(plan: Plan, failed: set[str]) -> Path:
    """Rewrite ``<runs_dir>/summary.csv`` with one row per planned run, in plan order.

    Returns
    -------
    Path
        The summary file.
    """
    plan.runs_dir.mkdir(parents=True, exist_ok=True)
    path = plan.runs_dir / "summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for run in plan.runs:
            writer.writerow(summary_row(plan, run, failed))
    return path


def train_command(plan: Plan, run: Run) -> list[str]:
    """The ``training.train`` command line of a run."""
    command = [
        sys.executable,
        "-m",
        "training.train",
        "--config",
        str(plan.config),
        "--slug",
        run.name,
        "--runs-dir",
        str(plan.runs_dir),
        *plan.train_args,
    ]
    for override in run.overrides:
        command += ["--set", override]
    return command


def execute(plan: Plan) -> set[str]:
    """Train every run that is not done, one after another; returns the failed names.

    A failing run is reported and skipped. On Ctrl-C the running training is stopped and the
    interrupt is passed on; its directory stays incomplete and is retried on the next start.
    """
    log_dir = plan.runs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    todo = [run for run in plan.runs if run_status(plan, run)[0] != "done"]
    print(
        f"{len(plan.runs)} runs in plan, {len(plan.runs) - len(todo)} done, "
        f"{len(todo)} to train",
        flush=True,
    )
    failed: set[str] = set()
    sweep_start = time.perf_counter()
    for index, run in enumerate(todo, start=1):
        start = time.perf_counter()
        print(f"[{index}/{len(todo)}] {time.strftime('%H:%M')} {run.name}", flush=True)
        with (log_dir / f"{run.name}.log").open("a") as log:
            process = subprocess.Popen(
                train_command(plan, run),
                cwd=REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                write_summary(plan, failed)
                raise
        minutes = (time.perf_counter() - start) / 60
        if code != 0 or run_status(plan, run)[0] != "done":
            failed.add(run.name)
            print(
                f"    FAILED (exit code {code}) after {minutes:.1f} min; "
                f"see {log_dir / (run.name + '.log')}",
                flush=True,
            )
        else:
            best = summary_row(plan, run, failed)
            print(
                f"    done in {minutes:.1f} min; best val_mse {float(best['val_mse']):.4g} "
                f"(epoch {best['best_epoch']})",
                flush=True,
            )
        write_summary(plan, failed)
    hours = (time.perf_counter() - sweep_start) / 3600
    print(f"sweep finished in {hours:.2f} h; {len(failed)} failed", flush=True)
    return failed


def print_status(plan: Plan) -> None:
    """Print each run's status, epochs and overrides."""
    for run in plan.runs:
        status, run_dir = run_status(plan, run)
        where = f" ({run_dir.name})" if run_dir is not None else ""
        print(f"{status:10s} {run.epochs:4d} ep  {run.name}{where}")
        print(f"           {' '.join(run.overrides)}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit code (1 if a run failed)."""
    parser = argparse.ArgumentParser(description="Run a training sweep from a plan.")
    parser.add_argument("--plan", required=True, help="plan YAML")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--list", action="store_true", help="validate, show status, train nothing"
    )
    action.add_argument(
        "--summary", action="store_true", help="only rewrite summary.csv"
    )
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    if args.list:
        print_status(plan)
        return 0
    if args.summary:
        print(f"wrote {write_summary(plan, set())}")
        return 0
    failed = execute(plan)
    print(f"summary: {write_summary(plan, failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
