"""Focused tests for dataset construction and PyTorch loading."""

from pathlib import Path

import torch

from data.create_dataset import acquisition_group, assign_groups, inspect_images
from data.data_pipeline import DynamicInpaintingDataset, enforce_observed_pixels
from data.download import image_folder
from training import REPO_ROOT

# Unpacked Zenodo images, written by ``python -m data.download``.
IMAGES = image_folder(REPO_ROOT / "downloads" / "Images")


def test_source_inventory_and_grouping():
    records, _ = inspect_images(IMAGES)
    assert len(records) == 517
    assert acquisition_group(Path("042.gwy.tiff")) == acquisition_group(
        Path("042.gwy (2).tiff")
    )
    assignments = assign_groups(records, 0.8, 0.1, 42)
    group_splits = {}
    checksum_splits = {}
    for split, split_records in assignments.items():
        for record in split_records:
            assert group_splits.setdefault(record["group"], split) == split
            assert checksum_splits.setdefault(record["checksum"], split) == split
    assert all(assignments[split] for split in ("train", "val", "test"))


def test_dynamic_dataset_is_reproducible_and_epoch_varying(tmp_path):
    source = next(
        path for path in IMAGES.iterdir() if path.name.endswith("gwy16bit.png")
    )
    destination = tmp_path / source.name
    destination.write_bytes(source.read_bytes())
    dataset = DynamicInpaintingDataset(
        tmp_path, variants_per_image=1, base_seed=7, augment=False
    )
    first = dataset[0]
    repeat = dataset[0]
    assert torch.equal(first["missing_mask"], repeat["missing_mask"])
    dataset.set_epoch(1)
    changed = dataset[0]
    assert not torch.equal(first["missing_mask"], changed["missing_mask"])
    assert first["input"].shape == (2, 200, 300)
    assert first["target"].shape == (1, 200, 300)
    assert first["target"].dtype == torch.float32
    assert 0.05 <= first["metadata"]["coverage"] <= 0.5
    assert set(torch.unique(first["missing_mask"]).tolist()) <= {0.0, 1.0}
    observed = first["missing_mask"] == 0
    assert torch.equal(first["damaged"][observed], first["target"][observed])


def test_enforce_observed_pixels():
    prediction = torch.ones((1, 2, 2))
    sample = {
        "damaged": torch.tensor([[[0.1, 0.2], [0.3, 0.4]]]),
        "missing_mask": torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]),
    }
    result = enforce_observed_pixels(prediction, sample)
    expected = torch.tensor([[[0.1, 1.0], [1.0, 0.4]]])
    assert torch.equal(result, expected)
