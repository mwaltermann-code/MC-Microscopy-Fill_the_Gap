"""Quick CPU tests for the shared parts of the ``scanning`` package."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from evaluation.predict import predict_mean_std
from models.unet.prob_unet import ProbUNet
from scanning.inference import (
    FunctionPredictor,
    RowInference,
    UNetPredictor,
    build_input,
    load_predictor,
    load_scale,
)
from scanning.metrics import (
    error_std_ratios,
    image_change,
    masked_mse,
    psnr,
    std_change,
    top_overlap,
)
from scanning.selection import (
    line_std,
    paste_rows,
    random_rows,
    regular_rows,
    row_rms,
    row_scores,
    top_rows,
)
from scanning.sequence import (
    frames_from_folder,
    frames_from_manifest,
    parse_frame_name,
    step_gaps,
)
from training import REPO_ROOT
from training.config import load_config

# isort: split
from data.data_pipeline import _make_sample
from data.scar import apply_scar

CONFIG = REPO_ROOT / "configs" / "dry_run.yaml"
SMALL_MODEL = [
    "model.channels=[8, 8, 8, 8]",
    "model.bottleneck=8",
    "model.norm_groups=4",
    "model.latent_channels=[4, 4, 4, 4]",
    "model.latent_dim=2",
    "model.fcomb_width=8",
]
MANIFEST = REPO_ROOT / "dataset" / "split_manifest.csv"


def make_run(tmp_path: Path, mode: str) -> Path:
    """A fake training run with a small untrained model in ``checkpoints/last.pt``."""
    config = load_config(
        CONFIG, [f"model.mode={mode}", "optim.bf16=false", *SMALL_MODEL]
    )
    run = tmp_path / "2026-01-01_000000_tiny"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    model = ProbUNet.from_config(config["model"])
    payload = {"model": model.state_dict(), "config": config, "epoch": 3}
    torch.save(payload, run / "checkpoints" / "last.pt")
    return run


# --- sequence -------------------------------------------------------------------------------


def test_parse_frame_name_with_suffix() -> None:
    number, time = parse_frame_name("2020-06-04_10-21-51__0255start.gwy16bit.png")
    assert number == 255
    assert (time.hour, time.minute, time.second) == (10, 21, 51)
    with pytest.raises(ValueError):
        parse_frame_name("002.gwy.tiff")


def test_folder_frames_ordered_by_number_with_gaps(tmp_path: Path) -> None:
    names = [
        "2020-06-04_10-46-51__0258.png",
        "2020-06-04_10-21-51__0255start.png",
        "2020-06-04_10-30-11__0256.png",
    ]
    for name in names:
        (tmp_path / name).touch()
    frames = frames_from_folder(tmp_path, "*.png")
    assert [f.number for f in frames] == [255, 256, 258]
    dt, gap = step_gaps(frames)
    assert list(gap) == [1, 2]
    assert list(dt) == [500.0, 1000.0]
    dt2, gap2 = step_gaps(frames, lag=2)
    assert list(gap2) == [3] and list(dt2) == [1500.0]


def test_test_sequence_from_manifest() -> None:
    frames = frames_from_manifest(
        MANIFEST, "date:2020-06-04", REPO_ROOT / "dataset" / "clean"
    )
    numbers = [f.number for f in frames]
    assert len(frames) == 43
    assert numbers[0] == 255 and numbers[-1] == 309
    assert numbers == sorted(numbers)
    assert 278 in numbers and not {275, 276, 277} & set(numbers)


# --- inference ------------------------------------------------------------------------------


def test_build_input_matches_dataset_sample() -> None:
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 65536, size=(200, 300), dtype=np.uint16)
    scanned = random_rows(200, 75, rng)
    missing = np.broadcast_to(~scanned[:, None], raw.shape)
    damaged = apply_scar(raw, missing, fill="black")
    expected = _make_sample(damaged, raw, missing, {})["input"]
    x = build_input(raw[None].astype(np.float32) / 65535.0, scanned[None])
    assert x.shape == (1, 2, 200, 300)
    assert torch.allclose(x[0], expected, atol=1e-7)


@pytest.mark.parametrize("mode", ["gaussian", "prob"])
def test_unet_predictor_matches_predict_mean_std(tmp_path: Path, mode: str) -> None:
    run = make_run(tmp_path, mode)
    predictor = UNetPredictor(run, "last", torch.device("cpu"), n_samples=3, seed=7)
    x = torch.rand(2, 2, 20, 30, generator=torch.Generator().manual_seed(0))
    mean, std = predictor.predict(x)
    expected_mean, expected_std = predict_mean_std(
        predictor.model, x, 3, torch.Generator().manual_seed(7)
    )
    assert torch.allclose(mean, expected_mean) and torch.allclose(std, expected_std)
    mean_again, _ = predictor.predict(x)
    assert torch.equal(mean, mean_again)


class _ConstantPredictor:
    """Predictor for the factory test: mean 0.5, std 0.1 (or no std)."""

    def __init__(self, device: torch.device, with_std: bool = True) -> None:
        self.device = device
        self.with_std = with_std

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Constant maps."""
        shape = (x.shape[0], x.shape[2], x.shape[3])
        std = torch.full(shape, 0.1) if self.with_std else None
        return torch.full(shape, 0.5), std


def make_constant_predictor(
    device: torch.device, with_std: bool = True
) -> _ConstantPredictor:
    """Factory named in the config of the factory test."""
    return _ConstantPredictor(device, with_std)


def test_load_predictor_from_run_or_factory(tmp_path: Path) -> None:
    run = make_run(tmp_path, "gaussian")
    device = torch.device("cpu")
    assert isinstance(load_predictor({"run": str(run)}, device), UNetPredictor)
    module = sys.modules[__name__].__name__
    factory = {
        "predictor": f"{module}:make_constant_predictor",
        "kwargs": {"with_std": False},
    }
    predictor = load_predictor(factory, device)
    assert isinstance(predictor, _ConstantPredictor) and not predictor.with_std
    with pytest.raises(ValueError):
        load_predictor({"run": str(run), "predictor": "a:b"}, device)


def test_load_scale(tmp_path: Path) -> None:
    (tmp_path / "calibration.json").write_text(json.dumps({"scale": 0.92}))
    assert load_scale({"from": str(tmp_path)}) == pytest.approx(0.92)
    assert load_scale({"scale": 2}) == 2.0
    (tmp_path / "edm.json").write_text(json.dumps({"scale": 1.9}))
    assert load_scale({"from": str(tmp_path / "edm.json")}) == pytest.approx(1.9)
    with pytest.raises(ValueError):
        load_scale({})


def test_row_inference_batches_and_scale() -> None:
    rng = np.random.default_rng(1)
    frames = rng.random((5, 20, 30)).astype(np.float32)
    scanned = np.stack([random_rows(20, 8, rng) for _ in range(5)])
    inference = RowInference(_ConstantPredictor(torch.device("cpu")), 2.0, batch_size=2)
    mean, std = inference(frames, scanned)
    assert mean.shape == (5, 20, 30) and np.allclose(std, 0.2)
    no_std = RowInference(_ConstantPredictor(torch.device("cpu"), False), 2.0, 2)
    assert no_std(frames, scanned)[1] is None


# --- selection ------------------------------------------------------------------------------


def test_top_rows_distinct_and_reproducible_ties() -> None:
    scores = np.zeros(200)
    scores[:10] = 1.0
    first = top_rows(scores, 50, np.random.default_rng(3))
    again = top_rows(scores, 50, np.random.default_rng(3))
    assert first.sum() == 50 and np.all(first[:10])
    assert np.array_equal(first, again)


def test_random_rows_exact_count() -> None:
    chosen = random_rows(200, 75, np.random.default_rng(0))
    assert chosen.dtype == bool and chosen.sum() == 75


@pytest.mark.parametrize("n_rows", [50, 75, 100])
def test_regular_rows_exact_count_and_shift(n_rows: int) -> None:
    first = regular_rows(200, n_rows, 0)
    second = regular_rows(200, n_rows, 1)
    assert first.sum() == n_rows and second.sum() == n_rows
    assert np.array_equal(np.roll(first, 1), second)
    period = -(-200 // n_rows)
    assert np.array_equal(regular_rows(200, n_rows, period), first)


def test_row_scores_modes() -> None:
    scanned = np.array([True, False, True, False])
    lines = np.array([9.0, 1.0, 9.0, 2.0])
    observed = np.array([0.3, 5.0, 0.4, 5.0])
    assert list(row_scores(scanned, lines, "error", observed)) == [0.3, 1.0, 0.4, 2.0]
    assert list(row_scores(scanned, lines, "age", c=0.7)) == [0.7, 1.0, 0.7, 2.0]
    assert list(row_scores(scanned, lines, "zero")) == [0.0, 1.0, 0.0, 2.0]
    with pytest.raises(ValueError):
        row_scores(scanned, lines, "error")


def test_error_score_zero_for_static_sequence_and_perfect_reconstruction() -> None:
    rng = np.random.default_rng(2)
    frame = rng.random((20, 30))
    scanned_prev = random_rows(20, 8, rng)
    recon_prev = paste_rows(frame, frame, scanned_prev)
    observed = row_rms(frame - recon_prev)
    scores = row_scores(
        random_rows(20, 8, rng), line_std(np.ones((20, 30))), "error", observed
    )
    assert np.all((scores == 0) | (scores == 1))


def test_line_std_is_rms_over_the_row() -> None:
    std = np.array([[3.0, 4.0], [1.0, 1.0]])
    assert np.allclose(line_std(std), [np.sqrt(12.5), 1.0])


# --- metrics --------------------------------------------------------------------------------


def test_identical_frames_zero_change_and_equal_ratios() -> None:
    rng = np.random.default_rng(4)
    truth = rng.random((20, 30))
    mean = truth + 0.01 * rng.standard_normal((20, 30))
    std = 0.01 + 0.01 * rng.random((20, 30))
    rows = random_rows(20, 10, rng)
    change = image_change(truth, truth)
    assert change["change_raw"] == 0 and change["change_affine"] < 1e-12
    ratios = error_std_ratios(truth, truth, mean, std, rows)
    assert ratios["ratio_next"] == ratios["ratio_same"]
    assert std_change(std, std, rows)["std_change_rms"] == 0


def test_affine_stretch_removed_by_fit() -> None:
    prev = np.random.default_rng(5).random((20, 30))
    change = image_change(prev, 1.3 * prev - 0.1)
    assert change["change_raw"] > 0.05
    assert change["change_affine"] < 1e-10
    assert change["affine_a"] == pytest.approx(1.3)


def test_top_overlap() -> None:
    rows = np.ones(6, dtype=bool)
    a = np.array([6.0, 5, 4, 3, 2, 1])
    assert top_overlap(a, a, rows, 3) == 1.0
    assert top_overlap(a, -a, rows, 3) == 0.0


def test_masked_mse_and_psnr() -> None:
    truth = np.zeros((2, 3))
    prediction = np.full((2, 3), 0.1)
    rows = np.array([True, False])
    assert masked_mse(truth, prediction, rows) == pytest.approx(0.01)
    assert psnr(0.01) == pytest.approx(20.0)


# --- frame change -----------------------------------------------------------------------------


def write_sequence(folder: Path, n_frames: int) -> None:
    """Synthetic 200 x 300 frames that drift slowly, named like the time series."""
    import tifffile

    folder.mkdir(parents=True)
    rng = np.random.default_rng(6)
    base = rng.random((200, 300))
    for t in range(n_frames):
        frame = np.roll(base, t, axis=1) * 60000 + 1000
        name = f"2020-06-04_10-{t:02d}-00__{300 + 2 * t:04d}.tif"
        tifffile.imwrite(folder / name, frame.astype(np.uint16))


def test_fixed_masks_reproducible() -> None:
    from scanning.frame_change import fixed_masks

    first, again = fixed_masks([50, 75], 200, 0), fixed_masks([50, 75], 200, 0)
    assert first[50].sum() == 50 and first[75].sum() == 75
    assert all(np.array_equal(first[n], again[n]) for n in first)


def test_frame_change_end_to_end(tmp_path: Path) -> None:
    from scanning.frame_change import main

    run = make_run(tmp_path, "gaussian")
    write_sequence(tmp_path / "frames", 5)
    config = {
        "model": {"run": str(run), "checkpoint": "last", "n_samples": 1, "seed": 0},
        "calibration": {"scale": 1.0},
        "sequence": {"folder": str(tmp_path / "frames"), "pattern": "*.tif"},
        "budgets": [50, 100],
        "seed": 0,
        "lags": [1, 2],
        "top_fractions": [0.25, 0.5],
        "far_pairs": 5,
        "far_min_distance": 3,
        "figure_budget": 50,
        "strip_frames": 3,
        "batch_size": 4,
    }
    path = tmp_path / "frame_change.yaml"
    path.write_text(yaml.safe_dump(config))
    run_dir = main(
        ["--config", str(path), "--device", "cpu", "--runs-dir", str(tmp_path / "runs")]
    )
    import csv

    with (run_dir / "pairs.csv").open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    # per budget: 4 lag-1 + 3 lag-2 pairs + 3 far pairs (distance >= 3 in 5 frames)
    assert len(pairs) == 20
    assert {p["frame_prev"] for p in pairs if p["lag"] == "1"} == {
        "300",
        "302",
        "304",
        "306",
    }
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary) == {"n50", "n100"} and "far" in summary["n50"]
    arrays = np.load(run_dir / "rows.npz")
    assert arrays["n50_line_std"].shape == (5, 200)
    for name in (
        "argument",
        "metrics_vs_frame",
        "row_rasters",
        "top_overlap_vs_lag",
        "strip",
    ):
        assert (run_dir / "figures" / f"{name}.png").is_file()


# --- score check -----------------------------------------------------------------------------


class _KnownFramePredictor:
    """Predictor that returns a known frame as mean and a constant std (perfect model)."""

    def __init__(self, frame: np.ndarray) -> None:
        self.device = torch.device("cpu")
        self.frame = torch.from_numpy(frame.astype(np.float32))

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The known frame for every input."""
        mean = self.frame.expand(x.shape[0], -1, -1).clone()
        return mean, torch.full_like(mean, 0.01)


def test_complement_sets_outside_scanned() -> None:
    from scanning.score_check import complement_sets, scan_sets

    sets = scan_sets(5, 200, 100, 0)
    others = complement_sets(sets, 100, 0)
    assert np.all(sets.sum(axis=1) == 100) and np.all(others.sum(axis=1) == 100)
    assert not np.any(sets & others)
    assert not np.array_equal(sets[0], sets[1])
    with pytest.raises(ValueError):
        complement_sets(scan_sets(2, 200, 120, 0), 120, 0)


def test_leave_out_median_excludes_own_and_neighbours() -> None:
    from scanning.score_check import leave_out_median

    values = np.array([1.0, 2.0, 3.0, 100.0, 5.0, 6.0])
    out = leave_out_median(values, exclude=1)
    assert out[3] == np.median([1.0, 2.0, 6.0])
    assert out[0] == np.median([3.0, 100.0, 5.0, 6.0])


def test_static_sequence_perfect_model_gives_zero_error_and_change() -> None:
    from scanning.score_check import budget_triples, combined_scores

    frame = np.random.default_rng(8).random((20, 30)).astype(np.float32)
    truth = np.repeat(frame[None], 4, axis=0)
    inference = RowInference(_KnownFramePredictor(frame), 1.0, batch_size=3)
    data = budget_triples(inference, truth, 8, seed=0)
    assert data.middle.tolist() == [1, 2]
    assert np.all(data.error[data.scanned] == 0)
    assert np.all(data.pure_change[np.isfinite(data.pure_change)] == 0)
    assert np.all(data.target == 0)
    assert np.allclose(data.sigma, 0.01)
    scores = combined_scores(data, "zero", 1.0)
    assert np.all(scores[data.scanned] == 0) and np.all(scores[~data.scanned] > 0)


def test_score_check_end_to_end(tmp_path: Path) -> None:
    from scanning.score_check import main

    run = make_run(tmp_path, "gaussian")
    write_sequence(tmp_path / "frames", 5)
    config = {
        "model": {"run": str(run), "checkpoint": "last", "n_samples": 1, "seed": 0},
        "calibration": {"scale": 1.0},
        "sequence": {"folder": str(tmp_path / "frames"), "pattern": "*.tif"},
        "budgets": [50, 100],
        "seed": 0,
        "k_range": [0.5, 2.0],
        "figure_budget": 50,
        "batch_size": 4,
    }
    path = tmp_path / "score_check.yaml"
    path.write_text(yaml.safe_dump(config))
    run_dir = main(
        ["--config", str(path), "--device", "cpu", "--runs-dir", str(tmp_path / "runs")]
    )
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary) == {"n50", "n100"}
    assert summary["n50"]["triples"] == 3
    assert summary["n50"]["decision"] in ("error", "age")
    arrays = np.load(run_dir / "rows.npz")
    assert arrays["n100_target"].shape == (3, 200)
    for name in ("score_histograms", "score_scatter", "ranking_vs_budget"):
        assert (run_dir / "figures" / f"{name}.png").is_file()


# --- scan loop -------------------------------------------------------------------------------


def test_decay_scores_shrink_per_scan_and_reset_when_unscanned() -> None:
    line = np.array([0.5, 0.4, 0.3, 0.2])
    first = np.array([True, False, False, False])
    after0 = row_scores(first, line, "decay", previous=None, decay=0.9)
    assert after0[0] == 0 and np.allclose(after0[1:], line[1:])
    scanned = np.array([False, True, False, False])
    after1 = row_scores(scanned, line, "decay", previous=after0, decay=0.9)
    assert after1[1] == pytest.approx(0.9 * 0.4) and after1[0] == 0.5
    after2 = row_scores(scanned, line, "decay", previous=after1, decay=0.9)
    assert after2[1] == pytest.approx(0.81 * 0.4)
    with pytest.raises(ValueError):
        row_scores(scanned, line, "decay", previous=after1, decay=None)


class _RandomStdPredictor:
    """Predictor with a mean of 0.5 and a std that varies smoothly between rows."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Std ``0.05 + 0.04 sin(row / 7)`` on unscanned rows, 0.001 on scanned rows."""
        height, width = x.shape[2], x.shape[3]
        rows = torch.arange(height, dtype=torch.float32)
        std = (0.05 + 0.04 * torch.sin(rows / 7.0))[:, None].expand(height, width)
        std = torch.where(x[:, 1] > 0, torch.tensor(0.001), std)
        return torch.full_like(std, 0.5), std


def _run_rules(rules: list[str], n_frames: int = 5) -> list:
    from scanning.simulate import RuleParams, loop_states, run_loop

    truth = np.random.default_rng(3).random((n_frames, 40, 30)).astype(np.float32)
    states = loop_states(rules, [10], 1, 40, seed=0)
    inference = RowInference(_RandomStdPredictor(), 1.0, batch_size=7)
    params = RuleParams(decay=0.9, grid_share=0.5)
    for _ in run_loop(inference, truth, states, params):
        pass
    return states


def test_every_rule_scans_n_distinct_rows_from_the_same_first_frame() -> None:
    from scanning.selection import RULES

    states = _run_rules(list(RULES))
    for state in states:
        history = np.stack(state.history)
        assert history.shape == (5, 40) and np.all(history.sum(axis=1) == 10)
        assert np.array_equal(history[0], states[0].first)


def test_decay_rule_rotates_rows() -> None:
    (state,) = _run_rules(["std_grid"], n_frames=8)
    history = np.stack(state.history)
    assert not np.array_equal(history[1], history[2])
    assert history[1:].any(axis=0).sum() > 10


def test_std_grid_scores_are_line_std_and_zero_after_first_frame() -> None:
    from scanning.selection import line_std, rule_scores

    std = np.random.default_rng(4).random((20, 30))
    scanned = np.zeros(20, dtype=bool)
    scanned[:5] = True
    scores = rule_scores("std_grid", None, scanned, std, 0.9)
    assert np.allclose(scores[5:], line_std(std)[5:]) and np.all(scores[:5] == 0)
    assert rule_scores("random", None, scanned, None, 0.9) is None
    with pytest.raises(ValueError):
        rule_scores("std_grid", None, scanned, None, 0.9)


def test_active_rules_drop_std_rules_without_std() -> None:
    from scanning.simulate import active_rules

    assert active_rules(["std_grid", "random", "regular"], False) == [
        "random",
        "regular",
    ]
    with pytest.raises(ValueError):
        active_rules(["std_grid", "std_grid"], True)
    with pytest.raises(ValueError):
        active_rules(["std_grid"], False)
    with pytest.raises(ValueError):
        active_rules(["oracle"], True)  # removed rule


def test_output_names_rename_only_the_method() -> None:
    from scanning.simulate import output_names

    assert output_names(["std_grid", "random"], "unet") == {
        "std_grid": "unet",
        "random": "random",
    }
    for bad in ("", "random", "regular"):
        with pytest.raises(ValueError):
            output_names(["std_grid"], bad)


def test_bootstrap_ci_contains_mean() -> None:
    from scanning.metrics import bootstrap_ci

    values = np.random.default_rng(5).normal(1.0, 0.1, 50)
    low, high = bootstrap_ci((values,), np.mean, 500, np.random.default_rng(0))
    assert low < values.mean() < high


def test_simulate_end_to_end(tmp_path: Path) -> None:
    import csv

    from scanning.simulate import main

    run = make_run(tmp_path, "gaussian")
    write_sequence(tmp_path / "frames", 5)
    config = {
        "model": {"run": str(run), "checkpoint": "last", "n_samples": 1, "seed": 0},
        "calibration": {"scale": 1.0},
        "sequence": {"folder": str(tmp_path / "frames"), "pattern": "*.tif"},
        "budgets": [50, 100],
        "rules": ["std_grid", "random", "regular"],
        "method_label": "unet",
        "decay": 0.9,
        "grid_share": 0.5,
        "seed": 0,
        "repeats": 2,
        "bootstrap": 50,
        "figure_budget": 50,
        "save_maps": True,
        "batch_size": 8,
    }
    path = tmp_path / "simulate.yaml"
    path.write_text(yaml.safe_dump(config))
    run_dir = main(
        ["--config", str(path), "--device", "cpu", "--runs-dir", str(tmp_path / "runs")]
    )
    with (run_dir / "frames.csv").open(newline="") as handle:
        frames = list(csv.DictReader(handle))
    assert len(frames) == 2 * 3 * 2 * 5  # budgets x rules x repeats x frames
    with (run_dir / "summary.csv").open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 6
    random_row = next(r for r in summary if r["rule"] == "random")
    assert float(random_row["diff_random"]) == 0.0
    main_row = next(r for r in summary if r["rule"] == "unet")
    assert "rel_diff_regular" in main_row and 0 < float(main_row["masked_ssim"]) <= 1
    assert "masked_pearson" in frames[0]
    histories = np.load(run_dir / "history.npz")
    assert histories["unet_n50"].shape == (2, 5, 200)
    assert len(list((run_dir / "maps" / "unet_n50" / "recon").glob("*.tif"))) == 5
    for name in (
        "comparison",
        "mse_vs_frame",
        "scan_history",
        "panel_n50",
        "panel_n100",
    ):
        assert (run_dir / "figures" / f"{name}.png").is_file()


def test_grid_rows_half_grid_rest_by_score() -> None:
    from scanning.selection import grid_rows

    scores = np.full(200, 0.01)
    scores[[11, 13, 17]] = 5.0  # high scores; those off the grid must be chosen
    chosen = grid_rows(scores, 75, 3, 0.5, np.random.default_rng(0))
    grid = regular_rows(200, 37, 3)
    assert chosen.sum() == 75 and np.all(chosen[grid])
    high = [r for r in (11, 13, 17) if not grid[r]]
    assert high and all(chosen[r] for r in high)


def test_grid_rows_rejects_bad_parameters() -> None:
    from scanning.selection import grid_rows, rule_rows

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        grid_rows(np.ones(200), 50, 1, 1.5, rng)
    with pytest.raises(ValueError):
        rule_rows("std_grid", 1, 50, np.ones(200), 200, rng)  # no grid_share


# --- other models and the comparison of runs ------------------------------------------------


def _fill_with_mean(
    image: np.ndarray, missing: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-image function for the tests: measured mean everywhere, std 0.05."""
    fill = float(image[~missing].mean())
    return np.where(missing, fill, image), np.full(image.shape, 0.05)


def make_function_predictor(device: torch.device) -> FunctionPredictor:
    """Factory named in the configs of the comparison test."""
    return FunctionPredictor(_fill_with_mean)


def test_function_predictor_keeps_shapes_and_measured_rows() -> None:
    frames = np.random.default_rng(3).random((3, 200, 300)).astype(np.float32)
    scanned = np.stack(
        [random_rows(200, 50, np.random.default_rng(i)) for i in range(3)]
    )
    inference = RowInference(FunctionPredictor(_fill_with_mean), 2.0, batch_size=2)
    mean, std = inference(frames, scanned)
    assert mean.shape == std.shape == (3, 200, 300)
    assert np.allclose(mean[0][scanned[0]], frames[0][scanned[0]])
    assert np.allclose(std, 0.1)
    no_std = FunctionPredictor(lambda image, missing: image)
    assert no_std.predict(build_input(frames, scanned))[1] is None
    bad = FunctionPredictor(lambda image, missing: image[:10])
    with pytest.raises(ValueError):
        bad.predict(build_input(frames, scanned))


def test_baseline_names() -> None:
    from scanning.plots import baseline_of

    assert baseline_of("random") == "random"
    assert baseline_of("regular (edm)") == "regular"
    assert baseline_of("unet") is None
    assert baseline_of("random_forest") is None


def _simulate_run(tmp_path: Path, model: dict, label: str, seed: int = 0) -> Path:
    """A finished B run on 4 synthetic frames."""
    from scanning.simulate import main

    if not (tmp_path / "frames").is_dir():
        write_sequence(tmp_path / "frames", 4)
    config = {
        "model": model,
        "calibration": {"scale": 1.0},
        "sequence": {"folder": str(tmp_path / "frames"), "pattern": "*.tif"},
        "budgets": [50, 100],
        "rules": ["std_grid", "random", "regular"],
        "method_label": label,
        "decay": 0.9,
        "grid_share": 0.5,
        "seed": seed,
        "repeats": 1,
        "bootstrap": 20,
        "figure_budget": 50,
        "save_maps": False,
        "batch_size": 8,
    }
    path = tmp_path / f"simulate_{label}_{seed}.yaml"
    path.write_text(yaml.safe_dump(config))
    return main(
        ["--config", str(path), "--device", "cpu", "--runs-dir", str(tmp_path / label)]
    )


def test_compare_end_to_end(tmp_path: Path) -> None:
    import csv

    from scanning.compare import main
    from scanning.simulate import load_panel_data

    unet = _simulate_run(tmp_path, {"run": str(make_run(tmp_path, "gaussian"))}, "unet")
    module = sys.modules[__name__].__name__
    other = _simulate_run(
        tmp_path, {"predictor": f"{module}:make_function_predictor"}, "fill"
    )
    step, truth, panel = load_panel_data(other / "panel.npz")
    assert step == 2 and truth.shape == (200, 300)
    assert set(panel) == {
        (n, r) for n in (50, 100) for r in ("fill", "random", "regular")
    }

    out = tmp_path / "out"
    for mode in ("first", "all"):
        result = main(
            [str(unet), str(other), "--baselines", mode, "--runs-dir", str(out)]
        )
        for name in (
            "comparison",
            "mse_vs_frame",
            "scan_history",
            "panel_n50",
            "panel_n100",
        ):
            assert (result / "figures" / f"{name}.png").is_file()
        with (result / "summary.csv").open(newline="") as handle:
            rules = {r["rule"] for r in csv.DictReader(handle)}
        expected = {"unet", "fill"}
        if mode == "first":
            expected |= {"random", "regular"}
        else:
            expected |= {
                f"{b} ({m})" for b in ("random", "regular") for m in ("unet", "fill")
            }
        assert rules == expected

    with pytest.raises(ValueError, match="distinct"):
        main([str(unet), str(unet), "--runs-dir", str(out)])
    shifted = _simulate_run(
        tmp_path, {"predictor": f"{module}:make_function_predictor"}, "fill", seed=1
    )
    with pytest.raises(ValueError, match="seed"):
        main([str(unet), str(shifted), "--runs-dir", str(out)])
