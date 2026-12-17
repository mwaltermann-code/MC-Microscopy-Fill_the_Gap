"""Local EDM experiment history, figures and cross-run reporting."""

import csv
import fcntl
import json
import os
import time

import torch
from matplotlib.figure import Figure
from torch.utils.tensorboard import SummaryWriter


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def compare(parent):
    """Serialize report refreshes when both GPUs finish validation together."""
    with (parent / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for path in sorted(parent.glob("*/run_summary.json")):
            row = {"run": path.parent.name, **json.loads(path.read_text())}
            for split in ("validation", "test"):
                file = path.parent / split / "summary.json"
                if file.exists():
                    summary = json.loads(file.read_text())
                    row.update(
                        {f"{split}_{k}": v for k, v in summary["metrics"].items()}
                    )
            rows.append(row)
        if rows:
            write_csv(parent / "comparison.csv", rows)
            columns = [
                "run",
                "width",
                "update",
                "best_update",
                "missing_MSE",
                "PSNR",
                "SSIM",
                "spectrum_error",
                "parameters",
                "elapsed_seconds",
                "peak_gpu_MiB",
            ]
            if any("test_PSNR" in row for row in rows):
                columns.extend(["test_PSNR", "test_SSIM"])
            lines = [
                "# EDM experiments",
                "",
                "Quality at the best validation update. Time includes validation.",
                "",
                " | ".join(columns),
                " | ".join(["---"] * len(columns)),
            ]
            for row in rows:
                values = [row.get(k, "—") for k in columns]
                lines.append(
                    " | ".join(
                        f"{v:.6g}" if isinstance(v, float) else str(v) for v in values
                    )
                )
            tmp = parent / "comparison.md.tmp"
            tmp.write_text("\n".join(lines) + "\n")
            tmp.replace(parent / "comparison.md")


class Tracker:
    def __init__(self, args, device, parameters, update):
        self.root = args.output
        self.device = device
        self.meta = {
            "width": args.base_width,
            "parameters": parameters,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "precision": args.precision,
        }
        self.start = time.monotonic()
        self.peak = 0
        self.history = {}
        elapsed = 0
        for group in ("training", "validation"):
            path = self.root / f"{group}_history.csv"
            rows = read_rows(path)
            kept = [r for r in rows if int(r["update"]) <= update]
            if len(kept) != len(rows):
                write_csv(path, kept)
            if kept:
                elapsed = max(elapsed, float(kept[-1]["elapsed_seconds"]))
                self.peak = max(self.peak, float(kept[-1]["peak_gpu_MiB"] or 0))
            self.history[group] = kept
        self.start -= elapsed
        self.writer = SummaryWriter(
            str(self.root / "tensorboard"), purge_step=update + 1 if update else None
        )
        for folder in ("plots", "visualizations"):
            (self.root / folder).mkdir(exist_ok=True)

    def log(self, group, update, **metrics):
        if self.device.type == "cuda":
            self.peak = max(
                self.peak, torch.cuda.max_memory_allocated(self.device) / 2**20
            )
        row = dict(
            update=update,
            **metrics,
            elapsed_seconds=round(time.monotonic() - self.start, 3),
            peak_gpu_MiB=round(self.peak, 2) if self.peak else "",
        )
        rows = self.history[group]
        path = self.root / f"{group}_history.csv"
        # Expand legacy CSV headers once on resume, leaving historical values blank.
        fields = list(rows[0]) if rows else list(row)
        if row.keys() - set(fields):
            write_csv(path, [*rows, row])
            rows[0] = dict.fromkeys([*fields, *row], "") | rows[0]
        else:
            with path.open("a" if rows else "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                if not rows:
                    writer.writeheader()
                writer.writerow(row)
        rows.append(row)
        for key, value in row.items():
            if key != "update" and value != "":
                self.writer.add_scalar(f"{group}/{key}", value, update)
        self.writer.flush()

    def preview(self, update, images):
        fig = Figure(figsize=(16, 3.2), layout="constrained")
        titles = [
            "Ground truth",
            "Damaged input",
            "EMA reconstruction",
            "Absolute error",
            "Sample SD (raw)",
        ]
        for i, (ax, title, data) in enumerate(
            zip(fig.subplots(1, 5), titles, images, strict=True)
        ):
            im = ax.imshow(
                data,
                cmap="gray" if i < 3 else "magma",
                vmin=0,
                vmax=1 if i < 3 else None,
            )
            ax.set_title(title)
            ax.set_axis_off()
            if i >= 3:
                fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.85)
        fig.suptitle(f"Validation • update {update:,}")
        fig.savefig(self.root / "visualizations" / f"step_{update:06d}.jpg", dpi=130)

    def report(self):
        val = self.history["validation"]
        best = next((r for r in reversed(val) if int(r["improved"])), {})
        current = val[-1]
        summary = {
            **self.meta,
            "best_update": int(best["update"]) if best else None,
            **{
                k: float(best[k])
                for k in ("missing_MSE", "PSNR", "SSIM", "spectrum_error")
                if best
            },
            **{k: current[k] for k in ("update", "elapsed_seconds", "peak_gpu_MiB")},
        }
        tmp = self.root / "run_summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2) + "\n")
        os.replace(tmp, self.root / "run_summary.json")
        compare(self.root.parent)
        for group, fields in [
            (
                "training",
                {
                    "loss": "training_loss",
                    "grad_norm": "gradient_norm",
                    "learning_rate": "learning_rate",
                },
            ),
            (
                "validation",
                {
                    "missing_MSE": "validation_mse",
                    "PSNR": "validation_psnr",
                    "SSIM": "validation_ssim",
                    "spectrum_error": "spectrum_error",
                },
            ),
        ]:
            rows = self.history[group]
            if not rows:
                continue
            for key, name in fields.items():
                fig = Figure(figsize=(7, 4), layout="constrained")
                ax = fig.subplots()
                ax.plot(
                    [int(r["update"]) for r in rows],
                    [float(r[key]) for r in rows],
                    color="#087e82",
                    marker="." if len(rows) < 80 else None,
                )
                ax.set(
                    xlabel="Optimizer update",
                    ylabel=key,
                    title=f"{self.root.name} • {group}",
                )
                ax.grid(alpha=0.2)
                fig.savefig(self.root / "plots" / f"{name}.jpg", dpi=130)
