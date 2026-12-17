"""Run directories and output files of the scanning scripts.

Every script writes into its own ``<runs-dir>/<timestamp>_<slug>/`` with the resolved config
(``config.yaml``) and a provenance record (``meta.json``: git commit, command, model and
calibration source, frame list), then its CSV / JSON / NPZ files and ``figures/``.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scanning.inference import RowInference
from scanning.sequence import Frame, step_gaps
from training.run_dir import collect_meta, create_run_dir, write_run_files


def start_run(
    runs_dir: str | Path,
    slug: str,
    script: str,
    config: dict[str, Any],
    inference: RowInference,
    frames: list[Frame],
) -> Path:
    """Create the run directory and write ``config.yaml`` and ``meta.json``."""
    run_dir = create_run_dir(runs_dir, slug)
    meta = collect_meta(
        int(config["seed"]),
        {
            "script": script,
            "model": config["model"],
            "calibration": config["calibration"],
            "calibration_scale": inference.scale,
            "frames": [f.name for f in frames],
            "dt_seconds": step_gaps(frames)[0].tolist(),
        },
    )
    write_run_files(run_dir, config, meta)
    return run_dir


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows (dicts) as CSV; columns are the union of all keys in first-seen order."""
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value: Any) -> Any:
    """Plain Python values for JSON: floats for numpy scalars, None for NaN and infinity."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path: Path, value: Any) -> None:
    """Write a JSON file (via ``json_ready``)."""
    path.write_text(json.dumps(json_ready(value), indent=2) + "\n")
