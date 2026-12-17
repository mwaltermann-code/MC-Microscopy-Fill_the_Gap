"""Quick CPU tests for calibration, pasting and the files written by ``evaluation.predict``."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
import yaml

from evaluation.predict import (
    coverage,
    fit_scale,
    main,
    predict_mean_std,
    summarise_by_damage_type,
    to_raw,
)
from models.prob_unet import ProbUNet
from training import REPO_ROOT
from training.config import load_config

# isort: split
# scar lives in src/, which the training package puts on sys.path.
from scar import read_image

CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"
SMALL_MODEL = [
    "model.channels=[8, 8, 8, 8]",
    "model.bottleneck=8",
    "model.norm_groups=4",
    "model.latent_channels=[4, 4, 4, 4]",
    "model.latent_dim=2",
    "model.fcomb_width=8",
]


def test_fit_scale_close_to_one_for_true_std() -> None:
    """Gaussian errors with the true std give s ~ 1 and calibrated coverage ~ level."""
    rng = np.random.default_rng(0)
    std = rng.uniform(0.01, 0.2, size=200_000)
    abs_err = np.abs(rng.normal(0.0, std))
    scale = fit_scale(abs_err, std, 0.9)
    assert scale == pytest.approx(1.0, abs=0.02)
    assert coverage(abs_err, std, 0.9, scale) == pytest.approx(0.9, abs=1e-3)


def test_fit_scale_recovers_wrong_std() -> None:
    """A std that is 3 times too small gives s ~ 3."""
    rng = np.random.default_rng(1)
    std = rng.uniform(0.01, 0.2, size=200_000)
    abs_err = np.abs(rng.normal(0.0, std))
    assert fit_scale(abs_err, std / 3, 0.9) == pytest.approx(3.0, rel=0.02)


def test_paste_exact_raw_values_and_zero_std() -> None:
    """Measured pixels keep their exact raw values; std is 0 there and scaled elsewhere."""
    rng = np.random.default_rng(2)
    damaged = rng.integers(0, 65536, size=(20, 30), dtype=np.uint16)
    missing = (rng.random((20, 30)) < 0.3).astype(np.float32)
    prediction = rng.uniform(-0.2, 1.2, size=(20, 30)).astype(np.float32)
    std = rng.uniform(0.01, 0.1, size=(20, 30)).astype(np.float32)
    recon, std_raw = to_raw(prediction, std, damaged, missing, scale=2.0)
    measured = missing == 0
    assert np.array_equal(recon[measured], damaged[measured].astype(np.float32))
    assert np.all(std_raw[measured] == 0)
    assert recon.min() >= 0 and recon.max() <= 65535
    assert np.allclose(std_raw[~measured], 2.0 * std[~measured] * 65535, rtol=1e-6)


def make_training_run(tmp_path: Path, mode: str) -> Path:
    """A fake training run with a small untrained model, its config and best.pt."""
    config = load_config(CONFIG, [f"model.mode={mode}", *SMALL_MODEL])
    run = tmp_path / "2026-01-01_000000_tiny"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    model = ProbUNet.from_config(config["model"])
    payload = {"model": model.state_dict(), "config": config, "epoch": 1}
    torch.save(payload, run / "checkpoints" / "best.pt")
    return run


@pytest.mark.parametrize("mode", ["mean", "prob"])
def test_predict_writes_files_named_like_manifest(tmp_path: Path, mode: str) -> None:
    """Files carry the manifest's output stems, measured pixels equal the truth, std 0."""
    run = make_training_run(tmp_path, mode)
    overrides = [
        "data.batch_size=3",
        "data.num_workers=0",
        "eval.samples=3",
        "optim.bf16=false",
    ]
    args = ["--run", str(run), "--device", "cpu", "--max-batches", "1"]
    args += ["--runs-dir", str(tmp_path / "evals")]
    eval_dir = main(args + [x for o in overrides for x in ("--set", o)])
    manifest = REPO_ROOT / "dataset" / "scarred" / "val" / "manifest.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))[:3]
    expected = sorted(Path(r["output"]).stem + ".tif" for r in rows)
    outputs = ["mean"] + (["sample"] if mode == "prob" else [])
    for name in outputs:
        assert (
            sorted(p.name for p in (eval_dir / f"recon_{name}").iterdir()) == expected
        )
        assert (eval_dir / f"scores_{name}.csv").is_file()
    assert (eval_dir / "std_mean").exists() == (mode == "prob")
    row = rows[0]
    recon = tifffile.imread(
        eval_dir / "recon_mean" / (Path(row["output"]).stem + ".tif")
    )
    truth = tifffile.imread(REPO_ROOT / "dataset" / "clean" / "val" / row["source"])
    missing = np.asarray(read_image(manifest.parent / row["mask"])) != 0
    assert recon.dtype == np.float32
    assert np.array_equal(recon[~missing], truth[~missing].astype(np.float32))
    if mode == "prob":
        std = tifffile.imread(
            eval_dir / "std_mean" / (Path(row["output"]).stem + ".tif")
        )
        assert np.all(std[~missing] == 0)
        assert np.all(std[missing] > 0)


def test_summarise_by_damage_type_counts_each_type() -> None:
    """An image with two types counts for both; means are per type."""
    rows = [
        {"damage_types": "lakes+lines", "PSNR": 30.0},
        {"damage_types": "lines", "PSNR": 40.0},
        {"damage_types": "cut", "PSNR": 20.0},
    ]
    result = summarise_by_damage_type(rows)
    assert list(result) == ["cut", "lakes", "lines"]
    assert result["lines"] == {"n_images": 2, "mean_PSNR": 35.0}
    assert result["lakes"]["mean_PSNR"] == 30.0


@pytest.mark.parametrize("mode", ["mean", "gaussian", "prob"])
def test_predict_mean_std_matches_sample_formula(mode: str) -> None:
    """Same numbers as the K-sample formula on ``ProbUNet.sample`` with the same seed."""
    config = load_config(CONFIG, [f"model.mode={mode}", *SMALL_MODEL])
    model = ProbUNet.from_config(config["model"]).eval()
    x = torch.rand(2, 2, 20, 30, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        means, logvars = model.sample(x, 4, torch.Generator().manual_seed(1))
    mean, std = predict_mean_std(model, x, 4, torch.Generator().manual_seed(1))
    assert mean.shape == (2, 20, 30)
    assert torch.allclose(mean, means.mean(dim=0)[:, 0])
    if mode == "mean":
        assert std is None
        return
    variance = torch.exp(logvars).mean(dim=0) + means.var(dim=0, unbiased=False)
    assert torch.allclose(std, variance.sqrt()[:, 0])
    if mode == "gaussian":
        assert torch.allclose(std, torch.exp(0.5 * logvars[0, :, 0]))
