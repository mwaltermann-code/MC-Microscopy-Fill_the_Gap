"""Quick CPU tests for the Phase 1 benchmark export (``evaluation.export_phase1``)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from evaluation.export_phase1 import benchmark_scale, main, quantise, std_map
from evaluation.predict import Predictions

# isort: split
# pytest puts tests/ on sys.path (no package), so the helper is imported by module name.
from test_predict import make_training_run

SHAPE = (200, 300)
FIELDS = ["sample_id", "source", "output", "mask", "label", "coverage", "seed", "specs"]


def test_quantise_keeps_measured_pixels_and_rounds() -> None:
    """Measured pixels keep raw values; missing ones are rint(65535 * clip(prediction))."""
    rng = np.random.default_rng(0)
    damaged = rng.integers(0, 65536, size=(20, 30), dtype=np.uint16)
    missing = (rng.random((20, 30)) < 0.4).astype(np.float32)
    prediction = rng.uniform(-0.2, 1.2, size=(20, 30)).astype(np.float32)
    recon = quantise(prediction, damaged, missing)
    sel = missing > 0.5
    assert recon.dtype == np.uint16
    assert np.array_equal(recon[~sel], damaged[~sel])
    expected = np.rint(65535 * np.clip(prediction, 0, 1)).astype(np.uint16)
    assert np.array_equal(recon[sel], expected[sel])


def test_std_map_raw_units_and_zero_on_measured() -> None:
    """std is scale * std * 65535 on missing pixels, 0 elsewhere, float32."""
    std = np.full((4, 5), 0.01, dtype=np.float32)
    missing = np.zeros((4, 5), dtype=np.float32)
    missing[1] = 1
    out = std_map(std, missing, 2.0)
    assert out.dtype == np.float32
    assert np.allclose(out[1], 2.0 * 0.01 * 65535)
    assert np.all(out[missing == 0] == 0)


def test_benchmark_scale_recovers_wrong_std() -> None:
    """A std 3 times too small gives a scale of about 3 (quantisation is negligible)."""
    rng = np.random.default_rng(1)
    n = 4
    target = rng.uniform(0.3, 0.7, size=(n, *SHAPE)).astype(np.float32)
    std = rng.uniform(0.005, 0.02, size=(n, *SHAPE)).astype(np.float32)
    mean = target + rng.normal(0.0, std).astype(np.float32)
    missing = np.ones((n, *SHAPE), dtype=np.float32)
    damaged = [np.zeros(SHAPE, dtype=np.uint16) for _ in range(n)]
    preds = Predictions(
        mean, std / 3, None, None, None, target, missing, list(range(n))
    )
    assert benchmark_scale(preds, damaged, 0.9, 1e-6) == pytest.approx(3.0, rel=0.03)


def make_benchmark(root: Path, n_images: int = 2) -> None:
    """A small fake benchmark with the Phase 1 layout and manifest columns."""
    rng = np.random.default_rng(2)
    for split in ("validation", "test"):
        clean = root / "clean" / split
        scarred = root / "scarred" / split
        for folder in (clean, scarred / "damaged", scarred / "masks"):
            folder.mkdir(parents=True)
        rows = []
        for i in range(n_images):
            source = f"{i:03d}.gwy.tiff"
            stem = f"{source}__regular_rows__p040__v00"
            truth = rng.integers(1000, 60000, size=SHAPE, dtype=np.uint16)
            missing = np.zeros(SHAPE, dtype=bool)
            missing[::5] = True
            tifffile.imwrite(clean / source, truth)
            tifffile.imwrite(
                scarred / "damaged" / f"{stem}.tiff", np.where(missing, 0, truth)
            )
            Image.fromarray(missing.astype(np.uint8) * 255).save(
                scarred / "masks" / f"{stem}.png"
            )
            rows.append(
                {
                    "sample_id": stem,
                    "source": source,
                    "output": f"damaged/{stem}.tiff",
                    "mask": f"masks/{stem}.png",
                    "label": "regular_rows",
                    "coverage": "0.2",
                    "seed": "1",
                    "specs": '[["regular_rows", {"fraction": 0.2}]]',
                }
            )
        with (scarred / "manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            writer.writerows(rows)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_export_writes_benchmark_files(tmp_path: Path, split: str) -> None:
    """One uint16 TIFF and two float32 std maps per output stem, measured pixels unchanged."""
    benchmark = tmp_path / "phase1_v1"
    make_benchmark(benchmark)
    run = make_training_run(tmp_path, "gaussian")
    overrides = ["data.batch_size=2", "data.num_workers=0", "optim.bf16=false"]
    args = ["--run", str(run), "--benchmark", str(benchmark), "--split", split]
    args += ["--device", "cpu", "--runs-dir", str(tmp_path / "exports")]
    out_dir = main(args + [x for o in overrides for x in ("--set", o)])

    scarred = benchmark / "scarred" / split
    with (scarred / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    stems = sorted(Path(r["output"]).stem for r in rows)
    assert sorted(p.stem for p in (out_dir / "reconstructions").iterdir()) == stems
    scale = json.loads((out_dir / "calibration.json").read_text())["scale"]
    assert np.isfinite(scale) and scale > 0
    for row in rows:
        stem = Path(row["output"]).stem
        recon = tifffile.imread(out_dir / "reconstructions" / f"{stem}.tiff")
        damaged = tifffile.imread(scarred / row["output"])
        missing = np.asarray(Image.open(scarred / row["mask"])) != 0
        assert recon.dtype == np.uint16 and recon.shape == SHAPE
        assert np.array_equal(recon[~missing], damaged[~missing])
        calibrated = np.load(out_dir / "uncertainty" / f"{stem}.npy")
        unscaled = np.load(out_dir / "uncertainty_raw" / f"{stem}.npy")
        for std in (calibrated, unscaled):
            assert std.dtype == np.float32 and std.shape == SHAPE
            assert np.all(np.isfinite(std)) and np.all(std[~missing] == 0)
            assert np.all(std[missing] > 0)
        assert np.allclose(calibrated, scale * unscaled, rtol=1e-5)
