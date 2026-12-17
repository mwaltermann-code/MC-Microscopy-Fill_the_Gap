"""Measure the inference time of the frozen U-Net per image (for the model comparison table).

Times what one prediction costs: forward pass of the model plus mean/std combination, with the
same settings as `evaluation.export_phase1` (bf16 autocast and channels_last on the GPU, one
sample in gaussian mode). Inputs are real damaged images of benchmark v2 (test split, first
`--images` manifest rows); data loading and the copy back to the CPU are not timed. CUDA is
synchronised around each timed batch; `--warmup` batches are discarded.

Run from the team repo root (`Fill_the_gap/Microscopy_Reconstruction/`):

    .venv/bin/python ../../scripts/time_unet_inference.py --out ../../results/unet_inference_time.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from evaluation.predict import combine_samples, load_model  # noqa: E402
from training.train import autocast  # noqa: E402

sys.path.insert(0, str(Path.cwd() / "src"))
from data_pipeline import ManifestInpaintingDataset  # noqa: E402


def load_inputs(manifest: Path, n: int) -> torch.Tensor:
    """[n, 2, H, W] inputs (damaged image, observed mask) as in `training.train.to_device`."""
    ds = ManifestInpaintingDataset(manifest)
    return torch.stack([ds[i]["input"] for i in range(n)])


def time_batches(model, x, batch, device, bf16, channels_last, warmup, repeats):
    """Seconds per image for each timed batch."""
    out = []
    starts = list(range(0, x.shape[0] - batch + 1, batch))
    plan = [starts[i % len(starts)] for i in range(warmup + repeats)]
    with torch.no_grad():
        for k, s in enumerate(plan):
            xb = x[s : s + batch].to(device)
            if channels_last:
                xb = xb.contiguous(memory_format=torch.channels_last)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with autocast(device, bf16):
                means, logvars = model.sample(xb, 1, None)
            mean, std = combine_samples(means, logvars)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if k >= warmup:
                out.append(dt / batch)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/2026-12-16_203044_gaussian_w64_2080")
    p.add_argument("--checkpoint", default="last")
    p.add_argument(
        "--manifest", default="phase1_team_v2/dataset/phase1_v2/scarred/test/manifest.csv"
    )
    p.add_argument("--images", type=int, default=64)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    x = load_inputs(Path(a.manifest), a.images)
    results = []
    settings = []
    if torch.cuda.is_available():
        settings += [("cuda", 1), ("cuda", 8)]
    settings += [("cpu", 1)]
    for dev_name, batch in settings:
        device = torch.device(dev_name)
        model, epoch = load_model(Path(a.run), a.checkpoint, device)
        model.eval()
        gpu = dev_name == "cuda"
        if gpu:
            model = model.to(memory_format=torch.channels_last)
            torch.cuda.reset_peak_memory_stats()
        repeats = a.repeats if gpu else max(5, a.repeats // 4)
        per_image = time_batches(model, x, batch, device, gpu, gpu, a.warmup, repeats)
        row = {
            "device": torch.cuda.get_device_name(0) if gpu else platform.processor() or "cpu",
            "device_type": dev_name,
            "batch_size": batch,
            "bf16": gpu,
            "timed_batches": len(per_image),
            "mean_seconds_per_image": statistics.mean(per_image),
            "median_seconds_per_image": statistics.median(per_image),
            "min_seconds_per_image": min(per_image),
        }
        if gpu:
            row["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        else:
            row["cpu_threads"] = torch.get_num_threads()
        results.append(row)
        print(json.dumps(row))

    payload = {
        "what": "U-Net inference time per image: forward pass + mean/std, data loading excluded",
        "run": a.run,
        "checkpoint": a.checkpoint,
        "epoch": epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "samples_per_std": 1,
        "inputs": f"{a.manifest}, first {a.images} rows, shape {list(x.shape[1:])}",
        "warmup_batches": a.warmup,
        "torch": torch.__version__,
        "date": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "results": results,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
