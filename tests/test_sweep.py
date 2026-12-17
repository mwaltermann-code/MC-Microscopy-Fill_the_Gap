"""Tests for the sweep runner: plan expansion and validation, run status, summary."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from training import REPO_ROOT
from training.sweep import (
    expand_entry,
    find_run_dirs,
    is_complete,
    load_plan,
    run_status,
    summary_row,
    write_summary,
)

CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"


def write_plan(tmp_path: Path, runs: list[dict], **extra: object) -> Path:
    """Write a plan YAML with the dry-run config and ``tmp_path / 'runs'`` as runs_dir."""
    plan = {"config": str(CONFIG), "runs_dir": str(tmp_path / "runs"), "runs": runs}
    plan.update(extra)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    return path


def fake_run(runs_dir: Path, stamp: str, name: str, epochs: int, curves: bool) -> Path:
    """A run directory with ``epochs`` metric rows (val_mse falls, then rises)."""
    run_dir = runs_dir / f"{stamp}_{name}"
    (run_dir / "figures").mkdir(parents=True)
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "val_mse", "val_psnr", "epoch_time_s"])
        for epoch in range(1, epochs + 1):
            writer.writerow([epoch, abs(epoch - 2) + 1.0, 30 + epoch, 60.0])
    if curves:
        (run_dir / "figures" / "curves.jpg").write_bytes(b"")
    return run_dir


def test_expand_grid_names_and_order() -> None:
    """A grid gives the Cartesian product, last axis fastest, tags joined to the name."""
    entry = {
        "name": "A",
        "set": ["model.mode=mean"],
        "grid": [
            {"w32": ["model.bottleneck=256"], "w48": ["model.bottleneck=384"]},
            {"lr1": ["optim.lr=1.0e-4"], "lr3": ["optim.lr=3.0e-4"]},
        ],
    }
    runs = expand_entry(entry)
    assert [name for name, _ in runs] == [
        "A_w32_lr1",
        "A_w32_lr3",
        "A_w48_lr1",
        "A_w48_lr3",
    ]
    assert runs[1][1] == ["model.mode=mean", "model.bottleneck=256", "optim.lr=3.0e-4"]


def test_expand_without_grid() -> None:
    """An entry without a grid is one run."""
    assert expand_entry({"name": "B", "set": ["seed=2"]}) == [("B", ["seed=2"])]


def test_load_plan_applies_common_overrides_and_epochs(tmp_path: Path) -> None:
    """Plan-wide overrides come first; epochs are read from the resolved config."""
    path = write_plan(
        tmp_path,
        [{"name": "r1", "set": ["optim.epochs=7"]}],
        set=["model.mode=mean"],
    )
    plan = load_plan(path)
    assert plan.runs[0].overrides == ["model.mode=mean", "optim.epochs=7"]
    assert plan.runs[0].epochs == 7


@pytest.mark.parametrize(
    ("runs", "error"),
    [
        ([{"name": "r", "set": ["model.no_such_key=1"]}], KeyError),
        ([{"name": "r"}, {"name": "r"}], ValueError),
        ([{"name": "r.1"}], ValueError),
        ([{"name": "r", "sett": []}], ValueError),
    ],
)
def test_load_plan_rejects_bad_plans(tmp_path: Path, runs: list, error: type) -> None:
    """Unknown override keys, repeated or invalid names and unknown keys fail at load."""
    with pytest.raises(error):
        load_plan(write_plan(tmp_path, runs))


def test_find_run_dirs_matches_exact_name(tmp_path: Path) -> None:
    """``A_w32`` does not pick up the directory of ``A_w32_lr1``."""
    fake_run(tmp_path, "2000-01-01_020000", "A_w32", 1, True)
    fake_run(tmp_path, "2000-01-01_020100", "A_w32_lr1", 1, True)
    assert [d.name for d in find_run_dirs(tmp_path, "A_w32")] == [
        "2000-01-01_020000_A_w32"
    ]


def test_is_complete_needs_all_epochs_and_curves(tmp_path: Path) -> None:
    """Complete only with the last epoch in metrics.csv and the final curves."""
    assert is_complete(fake_run(tmp_path, "2000-01-01_020000", "a", 3, True), 3)
    assert not is_complete(fake_run(tmp_path, "2000-01-01_020000", "b", 2, True), 3)
    assert not is_complete(fake_run(tmp_path, "2000-01-01_020000", "c", 3, False), 3)


def test_status_and_summary(tmp_path: Path) -> None:
    """Done beats an older or newer incomplete directory; the summary takes the best epoch."""
    plan = load_plan(
        write_plan(
            tmp_path,
            [
                {"name": "done", "set": ["optim.epochs=4"]},
                {"name": "broken", "set": ["optim.epochs=4"]},
                {"name": "never", "set": ["optim.epochs=4"]},
            ],
        )
    )
    runs_dir = plan.runs_dir
    fake_run(runs_dir, "2000-01-01_020000", "done", 4, True)
    fake_run(runs_dir, "2000-01-01_030000", "done", 1, False)
    fake_run(runs_dir, "2000-01-01_020000", "broken", 2, False)
    done, broken, never = plan.runs
    assert run_status(plan, done) == ("done", runs_dir / "2000-01-01_020000_done")
    assert run_status(plan, broken)[0] == "incomplete"
    assert run_status(plan, never) == ("missing", None)

    row = summary_row(plan, done, failed=set())
    assert (row["best_epoch"], row["val_mse"], row["last_val_mse"]) == (2, "1.0", "3.0")
    assert row["val_coverage_90"] == ""
    assert row["train_minutes"] == 4.0
    assert summary_row(plan, broken, failed={"broken"})["status"] == "failed"

    with write_summary(plan, failed=set()).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["name"] for r in rows] == ["done", "broken", "never"]
