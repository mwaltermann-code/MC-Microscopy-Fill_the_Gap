"""Quick CPU tests for config loading and the training dataset settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from training import REPO_ROOT
from training.config import apply_overrides, load_config
from training.data import build_dataset

CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"


def test_overrides_parse_yaml_values() -> None:
    """Overrides are parsed as YAML and do not change the input config."""
    base = {"optim": {"lr": 1.0}, "data": {"damage_pool": ["a"]}}
    new = apply_overrides(base, ["optim.lr=1e-3", "data.damage_pool=[lines, lakes]"])
    assert new["optim"]["lr"] == pytest.approx(1e-3)
    assert new["data"]["damage_pool"] == ["lines", "lakes"]
    assert base["optim"]["lr"] == 1.0


@pytest.mark.parametrize("entry", ["optim.lrr=1", "nosection.lr=1", "optim.lr"])
def test_bad_overrides_fail(entry: str) -> None:
    """Unknown keys and malformed entries raise instead of being ignored."""
    with pytest.raises((KeyError, ValueError)):
        apply_overrides({"optim": {"lr": 1.0}}, [entry])


def test_invalid_mode_fails() -> None:
    """An unknown model mode is rejected at load time."""
    with pytest.raises(ValueError, match="model.mode"):
        load_config(CONFIG, ["model.mode=diffusion"])


def test_invalid_likelihood_fails() -> None:
    """An unknown likelihood is rejected at load time; laplace is accepted."""
    with pytest.raises(ValueError, match="loss.likelihood"):
        load_config(CONFIG, ["loss.likelihood=cauchy"])
    assert (
        load_config(CONFIG, ["loss.likelihood=laplace"])["loss"]["likelihood"]
        == "laplace"
    )


def test_train_set_uses_pool_and_methods(tmp_path: Path) -> None:
    """Masks use only the configured damage types and number of methods."""
    config = load_config(
        CONFIG,
        [
            "data.damage_pool=[random_rows]",
            "data.methods_per_mask=[1, 1]",
            "data.variants_per_image=1",
        ],
    )
    train_set = build_dataset(config, "train")
    for index in range(0, len(train_set), 50):
        sample = train_set[index]
        assert sample["metadata"]["damage_types"] == "random_rows"
        low, high = config["data"]["coverage"]
        assert low <= sample["metadata"]["coverage"] <= high


def test_unknown_damage_type_fails() -> None:
    """An unknown damage type in the pool is rejected when the dataset is built."""
    config = load_config(CONFIG, ["data.damage_pool=[no_such_type]"])
    with pytest.raises(ValueError, match="pool"):
        build_dataset(config, "train")


def test_val_damage_types_from_specs() -> None:
    """Val metadata names the damage types, as encoded in each output file name."""
    val_set = build_dataset(load_config(CONFIG), "val")
    for index, row in enumerate(val_set.rows):
        # Names are <source>__<types>__v<n>.<ext>; the source may contain "__" itself.
        expected = row["output"].split("__")[-2]
        assert val_set[index]["metadata"]["damage_types"] == expected


def test_unknown_split_fails() -> None:
    """A split without a fixed manifest is rejected with a clear message."""
    with pytest.raises(ValueError, match="extra set"):
        build_dataset(load_config(CONFIG), "no_such_set")
