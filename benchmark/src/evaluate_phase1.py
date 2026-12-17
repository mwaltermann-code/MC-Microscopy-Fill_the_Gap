"""Score a complete split or run column interpolation. All paths refer to the extracted bundle."""

import argparse, csv, time, json
from pathlib import Path
from statistics import NormalDist
from collections import defaultdict
import numpy as np
import tifffile
from .generate_phase1_dataset import table, read, digest
from .evaluate import compute_metrics


def inputs(root, split):
    """Stream model inputs separately from the clean target path."""
    d = root / "scarred" / split
    seen = set()
    with (d / "manifest.csv").open() as f:
        for row in csv.DictReader(f):
            name = Path(row["output"]).stem
            if name in seen:
                raise ValueError(name)
            seen.add(name)
            yield (
                name,
                read(d / row["output"]),
                read(d / row["mask"]) != 0,
                root / "clean" / split / Path(row["source"]).name,
                row,
            )


def interpolate(x, m):
    """Interpolate along the vertical axis, with horizontal fallback for empty columns."""
    y = x.astype(float)
    y[m] = np.nan
    for arr in (y.T, y):
        for col in arr:
            idx = np.flatnonzero(np.isfinite(col))
            if idx.size:
                col[:] = np.interp(np.arange(len(col)), idx, col[idx])
    if not np.isfinite(y).all():
        raise ValueError("No measurements")
    return np.rint(y).astype("uint16")


def uncertainty(path, name, m, err, prefix):
    u = np.load(path / (name + ".npy"), allow_pickle=False)
    if (
        u.dtype != np.float32
        or u.shape != m.shape
        or not np.isfinite(u).all()
        or u.min() < 0
    ):
        raise ValueError(name)
    s = u[m] / 65535.0
    out = {}
    for level in (50, 80, 90, 95):
        out[f"{prefix}coverage_{level}"] = np.mean(
            err <= NormalDist().inv_cdf(0.5 + level / 200) * s
        )
    out[prefix + "calibration_error"] = np.mean(
        [abs(v - l / 100) for l, v in zip((50, 80, 90, 95), out.values())]
    )
    risk = np.cumsum(err[np.argsort(s, kind="stable")] ** 2)
    for level in range(10, 101, 10):
        k = max(1, len(err) * level // 100)
        out[f"{prefix}risk_{level}"] = risk[k - 1] / k
    return u / 65535.0, out


def score(a):
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "reconstructions" if a.baseline else a.recon
    rows = []
    groups = defaultdict(list)
    for name, x, m, source, r in inputs(a.dataset, a.split):
        p = rec / (name + ".tiff")
        if a.baseline:
            rec.mkdir(exist_ok=True)
            t = time.perf_counter()
            y = interpolate(x, m)
            elapsed = time.perf_counter() - t
            tifffile.imwrite(p, y)
        y = tifffile.imread(p)
        if (
            y.dtype != np.uint16
            or y.shape != x.shape
            or not np.array_equal(y[~m], x[~m])
        ):
            raise ValueError(f"Invalid prediction or changed observations: {p}")
        gt = read(source) / 65535.0
        pred = y / 65535.0
        err = np.abs(gt[m] - pred[m])
        u = None
        extra = {}
        for path, prefix in [(a.raw_uncertainty, "raw_"), (a.uncertainty, "")]:
            if path:
                u, stats = uncertainty(path, name, m, err, prefix)
                extra.update(stats)
        metrics = compute_metrics(gt, pred, m, u, data_range=1.0)
        metrics.update(extra)
        if a.baseline:
            metrics["inference_ms"] = elapsed * 1000
        key = (
            (r["label"], int(round(100 * m.mean())))
            if "target_coverage" in r
            else ("mixed", 0)
        )
        row = dict(
            model=a.model_name,
            split=a.split,
            name=name,
            source=source.name,
            pattern=key[0],
            percent=key[1],
            pixels=len(err),
            fingerprint=digest(gt.tobytes() + m.tobytes()),
            **metrics,
        )
        rows.append(row)
        groups[key].append(row)
    if (
        len(rows) not in (156, 1404)
        and not (a.dataset / "benchmark_config.json").exists()
    ):
        raise ValueError("Incomplete benchmark")
    if (a.dataset / "benchmark_config.json").exists():
        from .generate_phase1_dataset import verify

        verify(a.dataset)
    if len({r["source"] for r in rows}) != 52:
        raise ValueError("Incomplete sources")
    table(out / "per_image.csv", rows)
    summary = []
    for (pattern, percent), items in groups.items():
        s = dict(
            model=a.model_name,
            pattern=pattern,
            percent=percent,
            count=len(items),
            pooled_MSE=np.average(
                [r["MSE"] for r in items], weights=[r["pixels"] for r in items]
            ),
        )
        for k in metrics:
            values = np.array([r[k] for r in items])
            values = values[~np.isnan(values)]
            for suffix, fn in [("", np.mean), ("_sd", np.std), ("_median", np.median)]:
                s[k + suffix] = fn(values) if len(values) else np.nan
        summary.append(s)
    table(out / "summary.csv", summary)
    (out / "run.json").write_text(json.dumps(vars(a), default=str, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("dataset/phase1_v2"))
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--baseline", action="store_true")
    g.add_argument("--recon", type=Path)
    p.add_argument("--model-name")
    for k in ("uncertainty", "raw-uncertainty"):
        p.add_argument("--" + k, type=Path)
    a = p.parse_args()
    a.model_name = a.model_name or ("linear" if a.baseline else "model")
    score(a)
