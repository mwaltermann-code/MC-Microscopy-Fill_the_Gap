"""Ordered frame sequences: file lists, frame numbers, times and loading.

The time-series scans are named ``YYYY-MM-DD_HH-MM-SS__0NNN<suffix>.gwy16bit.png``; ``NNN`` is the
frame number. Frames are ordered by that number. Some numbers are missing, so the step between
two available frames can span several scan intervals; the gap in seconds (from the times in the
names) and in frame numbers is kept for every step, and nothing assumes equal steps.

A sequence comes from a group of ``dataset/data_analysis/split_manifest.csv`` (e.g.
``date:2020-06-04``, the test sequence) or from a folder and a glob pattern. Frames are loaded
in normalised units (raw / 65535), as the model sees them.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

import training  # noqa: F401  (side effect: src/ on sys.path)

# isort: split
from data_pipeline import UINT16_SCALE, _read_grayscale

_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})__(\d+)([^.]*)\.")
_TIME_FORMAT = "%Y-%m-%d_%H-%M-%S"


@dataclass(frozen=True)
class Frame:
    """One frame of a sequence.

    Attributes
    ----------
    path : Path
        Clean image file.
    number : int
        Frame number from the name.
    time : datetime
        Scan time from the name.
    """

    path: Path
    number: int
    time: datetime

    @property
    def name(self) -> str:
        """File name."""
        return self.path.name


def parse_frame_name(name: str) -> tuple[int, datetime]:
    """Frame number and time from a file name.

    Raises
    ------
    ValueError
        If the name does not follow ``YYYY-MM-DD_HH-MM-SS__NNNN<suffix>.<ext>``.
    """
    match = _NAME.match(name)
    if match is None:
        raise ValueError(f"not a time-series frame name: {name}")
    return int(match.group(2)), datetime.strptime(match.group(1), _TIME_FORMAT)


def _ordered(paths: list[Path]) -> list[Frame]:
    """Frames for the paths, ordered by frame number; fails on repeated numbers."""
    frames = []
    for path in paths:
        number, time = parse_frame_name(path.name)
        frames.append(Frame(path=path, number=number, time=time))
    frames.sort(key=lambda f: f.number)
    numbers = [f.number for f in frames]
    if len(set(numbers)) != len(numbers):
        raise ValueError("repeated frame numbers in the sequence")
    if len(frames) < 2:
        raise ValueError(f"a sequence needs at least 2 frames, got {len(frames)}")
    return frames


def frames_from_manifest(manifest: Path, group: str, clean_root: Path) -> list[Frame]:
    """Frames of one group of the split manifest, ordered by frame number.

    Parameters
    ----------
    manifest : Path
        ``split_manifest.csv`` (columns ``filename``, ``split``, ``group``).
    group : str
        Group name, e.g. ``date:2020-06-04``.
    clean_root : Path
        ``dataset/clean``; files are read from ``<clean_root>/<split>/<filename>``.

    Raises
    ------
    FileNotFoundError
        If a listed frame file is missing.
    ValueError
        If the group has fewer than 2 frames or repeated frame numbers.
    """
    with manifest.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["group"] == group]
    paths = [clean_root / r["split"] / r["filename"] for r in rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"frame file not found: {path}")
    return _ordered(paths)


def frames_from_folder(folder: Path, pattern: str) -> list[Frame]:
    """Frames matching a glob pattern in a folder, ordered by frame number."""
    return _ordered(sorted(folder.glob(pattern)))


def load_frames(frames: list[Frame]) -> np.ndarray:
    """Frames as ``[T, H, W]`` float32 in normalised units (raw / 65535)."""
    return np.stack(
        [_read_grayscale(f.path).astype(np.float32) / UINT16_SCALE for f in frames]
    )


def step_gaps(frames: list[Frame], lag: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Gaps between frame i and frame i + lag of the sequence.

    Returns
    -------
    dt_seconds : np.ndarray
        ``[T - lag]`` time gaps in seconds.
    number_gap : np.ndarray
        ``[T - lag]`` differences of the frame numbers (scan intervals spanned).
    """
    if lag < 1:
        raise ValueError("lag must be >= 1")
    dt = [(b.time - a.time).total_seconds() for a, b in zip(frames, frames[lag:])]
    gap = [b.number - a.number for a, b in zip(frames, frames[lag:])]
    return np.asarray(dt, dtype=np.float64), np.asarray(gap, dtype=np.int64)
