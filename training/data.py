"""Datasets and data loaders for training and evaluation.

Builds the team's datasets from ``src/data_pipeline.py`` with the settings of the ``data``
section of a config:

- train: ``DynamicInpaintingDataset`` on ``<root>/clean/train``, masks made on the fly; call
  ``train_set.set_epoch(epoch)`` before every epoch so the masks change between epochs. With a
  ``data.target_masks`` section the masks come from ``mask_sampler.TargetCoverageSampler``
  (target fraction per mask); without it, from scar.py's random settings filtered by
  ``data.coverage`` (keys ``damage_pool``, ``methods_per_mask``, ``coverage``).
- checkpoint selection: the fixed set named by ``data.val_split`` (default ``val``), see
  ``selection_split``.
- val / test: ``ManifestInpaintingDataset`` on ``<root>/scarred/<split>/manifest.csv``, fixed.

Each sample is a dict with ``input`` ``[2, H, W]`` (damaged image, observed mask), ``damaged``,
``target`` and ``missing_mask`` ``[1, H, W]`` (1 = missing), values in [0, 1], and ``metadata``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from training.config import resolve_path

# isort: split
# data_pipeline lives in src/, which the training package puts on sys.path.
from data_pipeline import (
    DynamicInpaintingDataset,
    ManifestInpaintingDataset,
    seed_worker,
)
from mask_sampler import TargetCoverageSampler

SPLITS = ("train", "val", "test")
DEFAULT_VAL_SPLIT = "val"


def selection_split(config: dict[str, Any]) -> str:
    """Name of the fixed set used for validation during training (checkpoint selection).

    Parameters
    ----------
    config : dict
        Resolved config.

    Returns
    -------
    str
        ``data.val_split``, or ``val`` for configs without that key.
    """
    return str(config["data"].get("val_split", DEFAULT_VAL_SPLIT))


def build_mask_sampler(config: dict[str, Any]) -> TargetCoverageSampler | None:
    """Build the target-fraction mask sampler of a config, if it has one.

    Parameters
    ----------
    config : dict
        Resolved config.

    Returns
    -------
    TargetCoverageSampler or None
        Sampler from ``data.target_masks``; None if the config has no such section.
    """
    section = config["data"].get("target_masks")
    return None if section is None else TargetCoverageSampler.from_config(section)


def build_dataset(config: dict[str, Any], split: str) -> Dataset:
    """Build the dataset of one split.

    Parameters
    ----------
    config : dict
        Resolved config (uses ``seed`` and the ``data`` section).
    split : str
        ``train``, ``val``, ``test`` or the name of an extra fixed evaluation set: any
        folder ``<data.root>/scarred/<split>/`` with a scar.py ``manifest.csv`` (e.g.
        ``val_areas``).

    Returns
    -------
    Dataset
        ``DynamicInpaintingDataset`` for train, ``ManifestInpaintingDataset`` otherwise.

    Raises
    ------
    ValueError
        If ``split`` is neither ``train`` nor a folder with a manifest.
    """
    data = config["data"]
    root = resolve_path(data["root"])
    manifest = root / "scarred" / split / "manifest.csv"
    if split != "train" and not manifest.is_file():
        raise ValueError(
            f"split must be one of {SPLITS} or an extra set with {manifest}, got {split!r}"
        )
    if split == "train":
        sampler = build_mask_sampler(config)
        common = {
            "variants_per_image": int(data["variants_per_image"]),
            "base_seed": int(config["seed"]),
            "augment": bool(data["flips"]),
        }
        if sampler is not None:
            return DynamicInpaintingDataset(
                root / "clean" / "train", mask_sampler=sampler, **common
            )
        return DynamicInpaintingDataset(
            root / "clean" / "train",
            min_coverage=float(data["coverage"][0]),
            max_coverage=float(data["coverage"][1]),
            pool=list(data["damage_pool"]),
            methods_per_mask=(
                int(data["methods_per_mask"][0]),
                int(data["methods_per_mask"][1]),
            ),
            **common,
        )
    return ManifestInpaintingDataset(manifest)


def build_loader(
    config: dict[str, Any], dataset: Dataset, shuffle: bool, seed: int | None = None
) -> DataLoader:
    """Wrap a dataset in a DataLoader with the hardware settings of the config.

    Parameters
    ----------
    config : dict
        Resolved config (uses the ``data`` section).
    dataset : Dataset
        Dataset to load from.
    shuffle : bool
        Shuffle the order every epoch (training).
    seed : int, optional
        Seed of the shuffling generator; required when ``shuffle`` is true.

    Returns
    -------
    DataLoader
        Loader yielding batched sample dicts.

    Raises
    ------
    ValueError
        If ``shuffle`` is true and no seed is given.
    """
    data = config["data"]
    workers = int(data["num_workers"])
    generator = None
    if shuffle:
        if seed is None:
            raise ValueError("a seed is required for a shuffling loader")
        generator = torch.Generator().manual_seed(int(seed))
    options: dict[str, Any] = {}
    if workers > 0:
        options = {
            "persistent_workers": bool(data["persistent_workers"]),
            "prefetch_factor": int(data["prefetch_factor"]),
            "worker_init_fn": seed_worker,
        }
    return DataLoader(
        dataset,
        batch_size=int(data["batch_size"]),
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=bool(data["pin_memory"]) and torch.cuda.is_available(),
        drop_last=False,
        **options,
    )
