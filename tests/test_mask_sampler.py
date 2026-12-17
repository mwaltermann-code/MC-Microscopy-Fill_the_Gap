"""Tests for the target-fraction mask sampler, its config keys, mask check and fixed sets."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
import torch

from training import REPO_ROOT
from training.check_masks import bin_table, is_pure_rows
from training.config import load_config, validate_config
from training.data import build_dataset, selection_split
from training.make_fixed_set import write_fixed_set

# isort: split
# data_pipeline and mask_sampler live in src/, which the training package puts on sys.path.
from data_pipeline import EXPECTED_SHAPE, ManifestInpaintingDataset
from mask_sampler import TargetCoverageSampler, draw_value

CONFIG = REPO_ROOT / "configs" / "gaussian_w64_2080.yaml"
OLD_CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"
AREA = ("blobs", "lakes")


def _section() -> dict[str, Any]:
    """Sampler settings of the 20-80 % config (a fresh copy)."""
    return copy.deepcopy(load_config(CONFIG)["data"]["target_masks"])


def test_config_loads_and_selects_on_val_2080() -> None:
    """The 20-80 % config is valid, builds a sampler and names its selection split."""
    config = load_config(CONFIG)
    assert selection_split(config) == "val_2080"
    assert selection_split(load_config(OLD_CONFIG)) == "val"


def test_accepted_masks_meet_target_and_pool() -> None:
    """Coverage lies within the tolerance of the target and inside the range; area methods
    appear only for targets from ``area_from`` on."""
    sampler = TargetCoverageSampler.from_config(_section())
    low, high = sampler.target
    for seed in range(40):
        draw = sampler.sample(EXPECTED_SHAPE, seed)
        assert draw.coverage == pytest.approx(draw.mask.mean())
        assert abs(draw.coverage - draw.target) <= sampler.tolerance
        assert low <= draw.coverage <= high
        names = [name for name, _ in draw.specs]
        assert 1 <= len(names) <= 3 and len(set(names)) == len(names)
        assert set(names) <= set(sampler.pool_for(draw.target))
        if draw.target < sampler.area_from:
            assert not set(names) & set(AREA)


def test_sampler_is_reproducible() -> None:
    """The same seed gives the same mask and specs; another seed a different mask."""
    sampler = TargetCoverageSampler.from_config(_section())
    a, b = sampler.sample(EXPECTED_SHAPE, 7), sampler.sample(EXPECTED_SHAPE, 7)
    assert (
        np.array_equal(a.mask, b.mask) and a.specs == b.specs and a.target == b.target
    )
    assert not np.array_equal(a.mask, sampler.sample(EXPECTED_SHAPE, 8).mask)


def test_draw_value_kinds() -> None:
    """Uniform, integers, choice, tuples of specs and constants give plain values in range."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert 0.1 <= draw_value({"uniform": [0.1, 0.2]}, rng) <= 0.2
        value = draw_value({"integers": [2, 3]}, rng)
        assert isinstance(value, int) and value in (2, 3)
        assert draw_value({"choice": [False, True]}, rng) in (False, True)
        pair = draw_value([1, {"integers": [5, 6]}], rng)
        assert isinstance(pair, tuple) and pair[0] == 1 and pair[1] in (5, 6)
    assert draw_value("horizontal", rng) == "horizontal"


def _broken(change: str) -> dict[str, Any]:
    """Sampler settings with one deliberate error."""
    section = _section()
    if change == "unknown_method":
        section["pool"] = [*section["pool"], "no_such_method"]
    elif change == "missing_weight":
        del section["weights"]["lines"]
    elif change == "unknown_keyword":
        section["settings"]["lines"]["width"] = 3
    elif change == "overlapping_pair":
        section["settings"]["pixel_runs"]["gap_range"] = [
            {"integers": [2, 50]},
            {"integers": [20, 120]},
        ]
    elif change == "bad_range":
        section["settings"]["random_rows"]["fraction"] = {"uniform": [0.8, 0.1]}
    elif change == "shared_pool":
        section["area_pool"] = ["blobs", "lines"]
    elif change == "missing_key":
        del section["tolerance"]
    return section


@pytest.mark.parametrize(
    "change",
    [
        "unknown_method",
        "missing_weight",
        "unknown_keyword",
        "overlapping_pair",
        "bad_range",
        "shared_pool",
        "missing_key",
    ],
)
def test_invalid_settings_fail(change: str) -> None:
    """Invalid sampler settings are rejected when the sampler is built."""
    with pytest.raises(ValueError):
        TargetCoverageSampler.from_config(_broken(change))


def test_config_rejects_old_keys_next_to_target_masks() -> None:
    """Filter keys next to target_masks would be ignored, so the config is rejected."""
    config = load_config(CONFIG)
    config["data"]["coverage"] = [0.05, 0.5]
    with pytest.raises(ValueError, match="target_masks"):
        validate_config(config)


def test_train_set_uses_target_masks() -> None:
    """With target_masks, training samples have coverage in the target range."""
    config = load_config(CONFIG, ["data.variants_per_image=1"])
    train_set = build_dataset(config, "train")
    assert train_set.mask_sampler is not None
    for index in range(0, len(train_set), 60):
        sample = train_set[index]
        coverage = float(sample["missing_mask"].mean())
        assert coverage == pytest.approx(sample["metadata"]["coverage"])
        assert 0.2 <= coverage <= 0.8
        observed = sample["missing_mask"] == 0
        assert torch.equal(sample["damaged"][observed], sample["target"][observed])


def test_bin_table_and_pure_rows() -> None:
    """Bins count masks by coverage; shares count masks containing a method."""
    records = [
        {"coverage": 0.25, "tries": 2, "methods": "random_rows"},
        {"coverage": 0.29, "tries": 4, "methods": "regular_rows+lines"},
        {"coverage": 0.80, "tries": 1, "methods": "regular_rows+random_rows"},
    ]
    table = bin_table(records, (0.2, 0.8), ["random_rows", "regular_rows", "lines"])
    assert len(table) == 6
    assert table[0]["n"] == 2 and table[0]["mean_tries"] == 3.0
    assert table[0]["pure_rows"] == 0.5 and table[0]["lines"] == 0.5
    assert table[-1]["n"] == 1 and table[-1]["pure_rows"] == 1.0
    assert is_pure_rows("regular_rows+random_rows") and not is_pure_rows(
        "random_rows+blobs"
    )


def test_fixed_set_round_trip(tmp_path: Path) -> None:
    """A written set loads with the manifest loader; observed pixels match the clean image,
    missing ones are 0, and coverage and target are recorded."""
    clean = tmp_path / "clean" / "val"
    clean.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.tiff", "b.tiff"):
        tifffile.imwrite(
            clean / name, rng.integers(1, 65535, EXPECTED_SHAPE, dtype=np.uint16)
        )
    sampler = TargetCoverageSampler.from_config(_section())
    out = tmp_path / "scarred" / "val_test"
    rows = write_fixed_set(sampler, clean, out, variants=2, base_seed=5)
    assert len(rows) == 4
    with pytest.raises(FileExistsError):
        write_fixed_set(sampler, clean, out, variants=2, base_seed=5)
    dataset = ManifestInpaintingDataset(out / "manifest.csv")
    for index, row in enumerate(rows):
        sample = dataset[index]
        missing = sample["missing_mask"] == 1
        assert float(missing.float().mean()) == pytest.approx(
            float(row["coverage"]), abs=1e-5
        )
        assert (
            abs(float(row["coverage"]) - float(row["target"]))
            <= sampler.tolerance + 1e-5
        )
        assert torch.equal(sample["damaged"][~missing], sample["target"][~missing])
        assert torch.all(sample["damaged"][missing] == 0)
