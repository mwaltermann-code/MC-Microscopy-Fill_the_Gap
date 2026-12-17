"""PyTorch datasets for microscopy inpainting.

Serves both models: clean images with masks drawn on the fly (training), fixed masked sets
described by a scar.py manifest (validation, test, benchmark), and clean images with a fixed
set of uniformly spaced retained rows (diffusion inference option ``--retained-rows``). Every
sample is a dict with ``input`` (masked image + observed mask), ``damaged``, ``target``,
``missing_mask`` and ``metadata``; images are scaled from uint16 to [0, 1].
"""

from __future__ import annotations

import csv
import json
import random
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - clear error for optional dependency
    raise ImportError(
        "data_pipeline.py requires PyTorch; install requirements-ml.txt"
    ) from exc

from data.mask_sampler import TargetCoverageSampler
from data.scar import SAMPLERS, apply_scar, make_mask, random_specs, read_image

IMAGE_EXTENSIONS = {".png", ".tif", ".tiff"}
EXPECTED_SHAPE = (200, 300)
UINT16_SCALE = 65535.0
SCAN_POOL = ("random_rows", "pixel_runs", "lines", "regular_rows")


def _read_grayscale(path: Path) -> np.ndarray:
    image = np.asarray(read_image(path))
    if image.ndim != 2 or image.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"{path}: expected grayscale shape {EXPECTED_SHAPE}, got {image.shape}"
        )
    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError(f"{path}: expected an integer 16-bit image, got {image.dtype}")
    if image.min() < 0 or image.max() > UINT16_SCALE:
        raise ValueError(f"{path}: values are outside the 16-bit unsigned range")
    return image


def _tensor(image: np.ndarray) -> torch.Tensor:
    normalized = np.asarray(image, dtype=np.float32) / UINT16_SCALE
    return torch.from_numpy(normalized.copy()).unsqueeze(0)


def _mask_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(mask, dtype=np.float32).copy()).unsqueeze(0)


def _make_sample(
    damaged: np.ndarray,
    target: np.ndarray,
    missing_mask: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    damaged_tensor = _tensor(damaged)
    target_tensor = _tensor(target)
    missing = _mask_tensor(missing_mask)
    observed = 1.0 - missing
    return {
        "input": torch.cat((damaged_tensor, observed), dim=0),
        "damaged": damaged_tensor,
        "target": target_tensor,
        "missing_mask": missing,
        "metadata": metadata,
    }


def _flip_sample(
    sample: dict[str, Any], horizontal: bool, vertical: bool
) -> dict[str, Any]:
    dims: list[int] = []
    if vertical:
        dims.append(-2)
    if horizontal:
        dims.append(-1)
    if dims:
        for key in ("input", "damaged", "target", "missing_mask"):
            sample[key] = torch.flip(sample[key], dims=dims)
    return sample


class DynamicInpaintingDataset(Dataset):
    """Clean images with deterministic, epoch-varying scan damage.

    By default, masks come from scar.py's random settings for ``pool`` and are redrawn until
    their coverage lies in [``min_coverage``, ``max_coverage``]. With ``mask_sampler``, masks come
    from that sampler instead (target fraction drawn per mask); ``pool``, ``methods_per_mask``
    and the coverage bounds are then not used. With ``controlled`` (diffusion training), each
    mask is one pattern (regular rows, random rows or pixel runs) at a whole percentage drawn
    uniformly from [``min_coverage``, ``max_coverage``], made by the benchmark's mask rules
    (``models.diffusion.controlled``).
    """

    def __init__(
        self,
        clean_dir: str | Path,
        variants_per_image: int = 10,
        base_seed: int = 1,
        min_coverage: float = 0.05,
        max_coverage: float = 0.5,
        augment: bool = True,
        pool: Sequence[str] = SCAN_POOL,
        methods_per_mask: tuple[int, int] = (1, 3),
        mask_sampler: TargetCoverageSampler | None = None,
        controlled: bool = False,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        self.files = sorted(
            path
            for path in self.clean_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.files:
            raise ValueError(f"no supported images found in {self.clean_dir}")
        if variants_per_image < 1:
            raise ValueError("variants_per_image must be at least 1")
        if not 0 <= min_coverage <= max_coverage <= 1:
            raise ValueError("coverage bounds must satisfy 0 <= min <= max <= 1")
        unknown = [name for name in pool if name not in SAMPLERS]
        if not pool or unknown:
            raise ValueError(
                f"pool must be non-empty names from {sorted(SAMPLERS)}, got unknown {unknown}"
            )
        low, high = (int(v) for v in methods_per_mask)
        if not 1 <= low <= high:
            raise ValueError(
                f"methods_per_mask must satisfy 1 <= min <= max, got {methods_per_mask}"
            )
        for path in self.files:
            _read_grayscale(path)
        self.variants_per_image = variants_per_image
        self.base_seed = int(base_seed)
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage
        self.augment = augment
        self.pool = tuple(pool)
        self.methods_per_mask = (low, high)
        self.mask_sampler = mask_sampler
        self.controlled = controlled
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.files) * self.variants_per_image

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _seed(self, index: int) -> int:
        token = f"{self.base_seed}|{self.epoch}|{index}|{self.files[index // self.variants_per_image].name}"
        return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        path = self.files[index // self.variants_per_image]
        target = _read_grayscale(path)
        seed = self._seed(index)
        if self.mask_sampler is not None:
            draw = self.mask_sampler.sample(EXPECTED_SHAPE, seed)
            specs, missing_mask, coverage = draw.specs, draw.mask, draw.coverage
        elif self.controlled:
            specs, missing_mask, coverage = self._controlled_mask(seed)
        else:
            specs, missing_mask, coverage = self._filtered_mask(seed, path.name)

        damaged = apply_scar(target, missing_mask, fill="black")
        metadata = {
            "source": path.name,
            "damage_types": "+".join(name for name, _ in specs),
            "coverage": coverage,
            "seed": seed,
            "original_dtype": str(target.dtype),
        }
        sample = _make_sample(damaged, target, missing_mask, metadata)
        if self.augment:
            aug_rng = np.random.default_rng(seed ^ 0xA5A5A5A5)
            sample = _flip_sample(
                sample, bool(aug_rng.integers(2)), bool(aug_rng.integers(2))
            )
        return sample

    def _filtered_mask(
        self, seed: int, name: str
    ) -> tuple[list[tuple[str, dict[str, Any]]], np.ndarray, float]:
        """Draw scar.py random masks until one lies within the coverage bounds."""
        specs: list[tuple[str, dict[str, Any]]] = []
        missing_mask = np.zeros(EXPECTED_SHAPE, dtype=bool)
        for attempt in range(50):
            rng = np.random.default_rng(seed + attempt)
            specs = random_specs(rng, k=self.methods_per_mask, pool=self.pool)
            missing_mask = make_mask(
                EXPECTED_SHAPE, specs, seed=int(rng.integers(2**32))
            )
            coverage = float(missing_mask.mean())
            if self.min_coverage <= coverage <= self.max_coverage:
                break
        else:
            raise RuntimeError(
                f"could not produce mask within coverage bounds for {name}"
            )
        return specs, missing_mask, coverage

    def _controlled_mask(
        self, seed: int
    ) -> tuple[list[tuple[str, dict[str, Any]]], np.ndarray, float]:
        """Draw one controlled single-pattern mask (diffusion training, ``controlled=True``)."""
        # Imported here: only diffusion training uses it, and it pulls in the benchmark generator.
        from models.diffusion.controlled import controlled_mask

        label, missing_mask = controlled_mask(
            seed, self.min_coverage, self.max_coverage
        )
        return [(label, {})], missing_mask, float(missing_mask.mean())


def _resolve_source(source: str, manifest_dir: Path) -> Path:
    path = Path(source)
    candidates = [
        path,
        manifest_dir / path,  # relative to the manifest, e.g. ../../clean/val/x.tiff
        manifest_dir / path.name,
        manifest_dir.parent.parent / "clean" / manifest_dir.name / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"cannot resolve clean source from manifest entry: {source}"
    )


def _damage_types(row: dict[str, str]) -> str:
    """Damage types of a manifest row, joined by '+', from its ``specs`` column.

    The ``label`` column holds the scar mode (e.g. ``random``), not the types; it is used
    only when a row has no specs.
    """
    specs = row.get("specs", "")
    if not specs:
        return row.get("label", "")
    return "+".join(str(name) for name, _ in json.loads(specs))


class ManifestInpaintingDataset(Dataset):
    """Fixed damaged/clean/mask triples described by scar.py's manifest."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        self.manifest_dir = self.manifest_path.parent
        with self.manifest_path.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"manifest has no samples: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        source = _resolve_source(row["source"], self.manifest_dir)
        damaged_path = self.manifest_dir / row["output"]
        mask_path = self.manifest_dir / row["mask"]
        target = _read_grayscale(source)
        damaged = _read_grayscale(damaged_path)
        missing_mask = np.asarray(read_image(mask_path)) != 0
        if missing_mask.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"{mask_path}: expected mask shape {EXPECTED_SHAPE}, got {missing_mask.shape}"
            )
        metadata = {
            "source": source.name,
            "output": row["output"],
            "damage_types": _damage_types(row),
            "coverage": float(row["coverage"]),
            "seed": int(row["seed"]),
            "original_dtype": str(target.dtype),
            "specs": row.get("specs", ""),
        }
        return _make_sample(damaged, target, missing_mask, metadata)


class RegularRowInpaintingDataset(Dataset):
    """Clean images masked with a fixed, uniformly spaced retained-row budget."""

    def __init__(self, clean_dir: str | Path, retained_fraction: float) -> None:
        self.clean_dir = Path(clean_dir)
        self.files = sorted(
            path
            for path in self.clean_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.files:
            raise ValueError(f"no supported images found in {self.clean_dir}")
        if not 0 < retained_fraction <= 1:
            raise ValueError("retained_fraction must satisfy 0 < fraction <= 1")
        self.retained_fraction = float(retained_fraction)
        retained_count = max(1, round(EXPECTED_SHAPE[0] * self.retained_fraction))
        self.retained_rows = np.unique(
            np.rint(np.linspace(0, EXPECTED_SHAPE[0] - 1, retained_count)).astype(int)
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.files[index]
        target = _read_grayscale(path)
        missing_mask = np.ones(EXPECTED_SHAPE, dtype=bool)
        missing_mask[self.retained_rows, :] = False
        damaged = apply_scar(target, missing_mask, fill="black")
        retained_percent = round(100 * len(self.retained_rows) / EXPECTED_SHAPE[0])
        metadata = {
            "source": path.name,
            "output": f"{path.stem}__retain_{retained_percent:02d}{path.suffix}",
            "damage_types": "controlled_regular_rows",
            "coverage": float(missing_mask.mean()),
            "seed": 0,
            "original_dtype": str(target.dtype),
        }
        return _make_sample(damaged, target, missing_mask, metadata)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloaders(
    dataset_root: str | Path,
    batch_size: int = 8,
    num_workers: int = 0,
    variants_per_image: int = 10,
    base_seed: int = 1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    root = Path(dataset_root)
    train_dataset = DynamicInpaintingDataset(
        root / "clean" / "train",
        variants_per_image=variants_per_image,
        base_seed=base_seed,
    )
    val_dataset = ManifestInpaintingDataset(root / "scarred" / "val" / "manifest.csv")
    test_dataset = ManifestInpaintingDataset(root / "scarred" / "test" / "manifest.csv")
    generator = torch.Generator().manual_seed(base_seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "worker_init_fn": seed_worker,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **common
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def enforce_observed_pixels(
    prediction: torch.Tensor, sample: dict[str, Any]
) -> torch.Tensor:
    """Copy measured pixels into a reconstruction before saving/evaluation."""
    missing = sample["missing_mask"]
    return prediction * missing + sample["damaged"] * (1.0 - missing)
