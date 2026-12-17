"""Configuration loading for training and evaluation.

A config is one YAML file (see ``configs/dry_run.yaml``) read into nested dicts. Command-line
overrides of the form ``section.key=value`` replace single entries; the value is parsed as YAML,
so ``optim.lr=1e-3`` gives a float and ``data.damage_pool=[lines]`` a list. Overrides may only
replace keys that already exist, so a typo fails instead of being ignored.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from models.prob_unet import CLAMP_MODES
from training import REPO_ROOT
from training.losses import LIKELIHOODS

# isort: split
# mask_sampler lives in src/, which the training package puts on sys.path.
from mask_sampler import TargetCoverageSampler

MODES = ("mean", "gaussian", "prob")
VARIANCE_HEADS = ("detached", "shared")
REQUIRED_SECTIONS = ("data", "model", "loss", "optim", "train", "eval")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config, apply overrides and validate it.

    Parameters
    ----------
    path : str or Path
        YAML config file.
    overrides : list of str, optional
        Entries ``dotted.key=value``; the value is parsed as YAML.

    Returns
    -------
    dict
        The resolved config.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    KeyError, ValueError, TypeError
        If an override names an unknown key or the config is invalid.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    config = apply_overrides(config, overrides or [])
    validate_config(config)
    return config


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Return a copy of ``config`` with ``dotted.key=value`` overrides applied.

    Parameters
    ----------
    config : dict
        Nested config.
    overrides : list of str
        Entries ``dotted.key=value``.

    Returns
    -------
    dict
        New config; the input is not changed.

    Raises
    ------
    ValueError
        If an entry has no ``=``, or a float entry gets a non-numeric value.
    KeyError
        If the dotted key does not exist in ``config``.
    """
    config = copy.deepcopy(config)
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(f"override must look like key=value, got {entry!r}")
        dotted, raw = entry.split("=", 1)
        keys = dotted.strip().split(".")
        node = config
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                raise KeyError(f"override {dotted!r}: no section {key!r}")
            node = node[key]
        if keys[-1] not in node:
            raise KeyError(f"override {dotted!r}: unknown key {keys[-1]!r}")
        value = yaml.safe_load(raw)
        if isinstance(node[keys[-1]], float) and not isinstance(value, float):
            # PyYAML reads "1e-3" as a string; float entries keep their type.
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"override {dotted!r}: expected a number") from exc
        node[keys[-1]] = value
    return config


def _check_range(name: str, value: Any, low: float | None = None) -> None:
    """Check that ``value`` is a two-element ascending range, optionally ``>= low``."""
    if not (
        isinstance(value, (list, tuple)) and len(value) == 2 and value[0] <= value[1]
    ):
        raise ValueError(f"{name} must be [min, max] with min <= max, got {value!r}")
    if low is not None and value[0] < low:
        raise ValueError(f"{name} must be >= {low}, got {value!r}")


def validate_config(config: dict[str, Any]) -> None:
    """Check sections and the values that would otherwise fail late or silently.

    Parameters
    ----------
    config : dict
        Resolved config.

    Raises
    ------
    ValueError
        If a section is missing or a value is invalid.
    TypeError
        If the seed is not an integer.
    """
    missing = [s for s in REQUIRED_SECTIONS if not isinstance(config.get(s), dict)]
    if missing:
        raise ValueError(f"config is missing sections: {missing}")
    if not isinstance(config.get("seed"), int):
        raise TypeError("config needs an integer 'seed'")
    data, model = config["data"], config["model"]
    if model["mode"] not in MODES:
        raise ValueError(f"model.mode must be one of {MODES}, got {model['mode']!r}")
    if "target_masks" in data:
        _check_target_masks(data)
    else:
        _check_range("data.methods_per_mask", data["methods_per_mask"], low=1)
        _check_range("data.coverage", data["coverage"], low=0)
        if data["coverage"][1] > 1:
            raise ValueError(
                f"data.coverage must be within [0, 1], got {data['coverage']!r}"
            )
        if not data["damage_pool"]:
            raise ValueError("data.damage_pool must not be empty")
    if not isinstance(data.get("val_split", "val"), str):
        raise TypeError("data.val_split must be the name of a fixed set")
    for key in ("batch_size", "variants_per_image"):
        if int(data[key]) < 1:
            raise ValueError(f"data.{key} must be >= 1")
    if int(data["num_workers"]) < 0:
        raise ValueError("data.num_workers must be >= 0")
    if model.get("variance_head") not in VARIANCE_HEADS:
        raise ValueError(
            f"model.variance_head must be one of {VARIANCE_HEADS}, "
            f"got {model.get('variance_head')!r}"
        )
    _check_range("model.logvar_clamp", model["logvar_clamp"])
    clamp_mode = model.get("logvar_clamp_mode", "hard")
    if clamp_mode not in CLAMP_MODES:
        raise ValueError(
            f"model.logvar_clamp_mode must be one of {CLAMP_MODES}, got {clamp_mode!r}"
        )
    likelihood = config["loss"].get("likelihood", "gaussian")
    if likelihood not in LIKELIHOODS:
        raise ValueError(
            f"loss.likelihood must be one of {LIKELIHOODS}, got {likelihood!r}"
        )
    _check_range("model.log_sigma_clamp", model["log_sigma_clamp"])


def _check_target_masks(data: dict[str, Any]) -> None:
    """Check the target-fraction mask settings of the ``data`` section.

    Parameters
    ----------
    data : dict
        ``data`` section with a ``target_masks`` entry.

    Raises
    ------
    ValueError
        If ``target_masks`` is invalid, or the filter keys (``damage_pool``,
        ``methods_per_mask``, ``coverage``) are also present: they would be ignored.
    TypeError
        If ``target_masks`` is not a mapping.
    """
    unused = [k for k in ("damage_pool", "methods_per_mask", "coverage") if k in data]
    if unused:
        raise ValueError(
            f"data.target_masks replaces data.{', data.'.join(unused)}; remove them"
        )
    if not isinstance(data["target_masks"], dict):
        raise TypeError("data.target_masks must be a mapping")
    TargetCoverageSampler.from_config(data["target_masks"])


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path; relative paths are taken from the repository root.

    Parameters
    ----------
    path : str or Path
        Path from the config.

    Returns
    -------
    Path
        Absolute path.
    """
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path
