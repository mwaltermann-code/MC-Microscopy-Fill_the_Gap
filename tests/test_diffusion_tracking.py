import csv
from argparse import Namespace

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from models.diffusion.tracking import Tracker


def test_resume_and_report(tmp_path):
    root = tmp_path / "width48"
    args = Namespace(
        output=root, base_width=48, seed=1, batch_size=1, precision="float32"
    )
    for start in (0, 1):
        tracker = Tracker(args, torch.device("cpu"), 101, start)
        step = start + 1
        tracker.log("training", step, loss=1 / step, grad_norm=1, learning_rate=0.001)
        tracker.log(
            "validation",
            step,
            improved=int(step == 1),
            missing_MSE=0.1 * step,
            PSNR=20,
            SSIM=0.8,
            spectrum_error=0.01,
        )
        if not start:
            tracker.log("training", 2, loss=9, grad_norm=1, learning_rate=0.001)
        tracker.writer.close()
    tracker.preview(2, [np.zeros((16, 16))] * 5)
    tracker.report()
    assert len(list((root / "plots").glob("*.jpg"))) == 7
    assert (root / "visualizations/step_000002.jpg").is_file()
    with (root / "training_history.csv").open() as stream:
        assert [float(row["loss"]) for row in csv.DictReader(stream)] == [1, 0.5]
    with (tmp_path / "comparison.csv").open() as stream:
        assert next(csv.DictReader(stream))["best_update"] == "1"
    events = EventAccumulator(str(root / "tensorboard")).Reload()
    assert [v.step for v in events.Scalars("validation/PSNR")] == [1, 2]


def test_uncertainty_on_resume(tmp_path):
    from models.diffusion.train import validate

    class Sampler(torch.nn.Module):
        def sample(self, damaged, missing, **kwargs):
            spread = damaged * missing * 0.1
            return torch.stack([damaged - spread, damaged + spread])

    device = torch.device("cpu")
    args = Namespace(
        output=tmp_path, base_width=48, seed=1, batch_size=2, precision="float32"
    )
    tracker = Tracker(args, device, 101, 0)
    tracker.log("validation", 1, missing_MSE=0.1)
    tracker.writer.close()
    tracker = Tracker(args, device, 101, 1)
    damaged = torch.linspace(0.1, 0.6, 512).reshape(2, 1, 16, 16)
    mask = torch.zeros_like(damaged)
    mask[:, :, :8] = 1
    target = damaged.clone()
    target[1] += 0.4 * damaged[1] * mask[1]
    batch = {"damaged": damaged, "missing_mask": mask, "target": target}
    metrics = validate(Sampler(), [batch], device, "float32", 1, 2, 5.0, 1, None)
    for step in (2, 3):
        tracker.log("validation", step, **metrics)
    tracker.writer.close()
    expected = {
        "coverage_90": 0.5,
        "mean_uncertainty_observed": 0.0,
        "mean_uncertainty_missing": float(damaged[mask.bool()].mean())
        * 0.1
        * np.sqrt(2),
    }
    assert "uncertainty_vs_error_Pearson" in metrics
    with (tmp_path / "validation_history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    events = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    for key, value in expected.items():
        assert rows[0][key] == ""
        assert np.isclose(float(rows[2][key]), value)
        assert np.isclose(events.Scalars("validation/" + key)[0].value, value)
