"""Run directories and their provenance record.

Every training or evaluation run writes into its own new directory
``<runs_dir>/YYYY-MM-DD_HHMMSS_<slug>/`` with ``meta.json`` (git commit and dirty flag, command,
seed, software versions, GPU, host, start time) and ``config.yaml`` (the resolved config).
Run outputs are never edited afterwards; a rerun gets a new directory.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from training import REPO_ROOT

_SLUG = re.compile(r"^[A-Za-z0-9_-]+$")


def create_run_dir(
    runs_dir: str | Path, slug: str, now: dt.datetime | None = None
) -> Path:
    """Create a new, empty run directory.

    Parameters
    ----------
    runs_dir : str or Path
        Parent directory (created if needed).
    slug : str
        Short name: letters, digits, ``_`` and ``-`` only.
    now : datetime, optional
        Time stamp of the name (default: current local time).

    Returns
    -------
    Path
        The new directory.

    Raises
    ------
    ValueError
        If the slug has other characters.
    FileExistsError
        If the directory exists already.
    """
    if not _SLUG.match(slug):
        raise ValueError(
            f"slug may contain only letters, digits, '_' and '-': {slug!r}"
        )
    stamp = (now or dt.datetime.now()).strftime("%Y-%m-%d_%H%M%S")
    run_dir = Path(runs_dir) / f"{stamp}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _git(*args: str) -> str:
    """Run a git command in the repository and return its stripped output."""
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def collect_meta(seed: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect the provenance of a run.

    Parameters
    ----------
    seed : int
        Seed of the run.
    extra : dict, optional
        Further entries (e.g. the training run an evaluation belongs to).

    Returns
    -------
    dict
        JSON-serialisable record.
    """
    cuda = torch.cuda.is_available()
    meta: dict[str, Any] = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "command": " ".join([sys.executable, *sys.argv]),
        "seed": int(seed),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "host": platform.node(),
        "start_time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    meta.update(extra or {})
    return meta


def write_run_files(
    run_dir: Path, config: dict[str, Any], meta: dict[str, Any]
) -> None:
    """Write ``meta.json`` and ``config.yaml`` into a run directory.

    Parameters
    ----------
    run_dir : Path
        Run directory.
    config : dict
        Resolved config.
    meta : dict
        Provenance record from ``collect_meta``.
    """
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (run_dir / "config.yaml").open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
