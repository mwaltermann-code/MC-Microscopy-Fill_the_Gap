"""Configs of the scanning scripts: loading, checks, and the objects built from them.

A scanning config (``configs/scan/*.yaml``) has the sections ``model`` and ``calibration``
(see ``scanning.inference``), ``sequence`` (``manifest`` + ``group`` + ``clean_root``, or
``folder`` + ``pattern``) and the script's own keys. ``--set dotted.key=value`` overrides work as
for training (``training.config.apply_overrides``: the key must exist in the file).
Relative paths are taken from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from scanning.inference import RowInference, load_predictor, load_scale
from scanning.sequence import Frame, frames_from_folder, frames_from_manifest
from training.config import apply_overrides, resolve_path

_SECTIONS = ("model", "calibration", "sequence")


def load_scan_config(
    path: str | Path, overrides: list[str] | None = None
) -> dict[str, Any]:
    """Load a scanning config and apply ``dotted.key=value`` overrides.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If a section is missing or an override names an unknown key.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    config = apply_overrides(config, overrides or [])
    for section in _SECTIONS:
        if not isinstance(config.get(section), dict):
            raise KeyError(f"{path}: section {section!r} missing")
    return config


def sequence_frames(section: dict[str, Any]) -> list[Frame]:
    """Frames of the sequence section, ordered by frame number.

    Raises
    ------
    ValueError
        If neither ``group`` nor ``folder`` is given, or both are.
    """
    by_group, by_folder = bool(section.get("group")), bool(section.get("folder"))
    if by_group == by_folder:
        raise ValueError("sequence section needs exactly one of 'group' and 'folder'")
    if by_group:
        return frames_from_manifest(
            resolve_path(section["manifest"]),
            str(section["group"]),
            resolve_path(section["clean_root"]),
        )
    return frames_from_folder(resolve_path(section["folder"]), str(section["pattern"]))


def build_inference(config: dict[str, Any], device: torch.device) -> RowInference:
    """Row inference from the ``model`` and ``calibration`` sections and ``batch_size``."""
    predictor = load_predictor(config["model"], device)
    return RowInference(
        predictor, load_scale(config["calibration"]), int(config["batch_size"])
    )


def sequence_name(section: dict[str, Any]) -> str:
    """Short name of a sequence for run directory names (e.g. ``2020-06-04``)."""
    if section.get("group"):
        return str(section["group"]).split(":")[-1]
    return resolve_path(section["folder"]).name


def common_args(description: str, default_config: str) -> argparse.ArgumentParser:
    """Argument parser with the options shared by the scanning entry points."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", default=default_config, help="scanning config (YAML)"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config entry, e.g. --set sequence.group=date:2020-06-16",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="use only the first frames (smoke runs)",
    )
    return parser
