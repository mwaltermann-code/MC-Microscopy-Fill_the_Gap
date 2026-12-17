"""Compare one or more scored directories for the same split."""

import argparse, csv, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .generate_phase1_dataset import table, read


def load(d, name):
    with (d / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)


def compare(dirs, out, examples):
    out.mkdir(parents=True, exist_ok=True)
    runs = [load(d, "per_image") for d in dirs]
    ids = [{r["name"]: (r["split"], r["fingerprint"]) for r in run} for run in runs]
    if any(x != ids[0] or len(x) != len(run) for x, run in zip(ids, runs)):
        raise ValueError("Different splits, masks, targets or duplicate IDs")
    models = [run[0]["model"] for run in runs]
    if len(set(models)) != len(models):
        raise ValueError("Model names must be distinct")
    rows = [r for d in dirs for r in load(d, "summary")]
    keys = sorted(set().union(*(r.keys() for r in rows)))
    table(out / "comparison.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    patterns = sorted({r["pattern"] for r in rows})
    metrics = [
        "PSNR",
        "SSIM",
        "MSE",
        "gradient_Pearson",
        "spectrum_error",
        "uncertainty_vs_error_Pearson",
        "coverage_90",
        "raw_coverage_90",
    ]
    for k in metrics:
        if k not in keys:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, name in enumerate(models):
            for j, pat in enumerate(patterns):
                group = sorted(
                    [
                        r
                        for r in rows
                        if r["model"] == name and r["pattern"] == pat and k in r
                    ],
                    key=lambda r: int(r["percent"]),
                )
                if group:
                    ax.plot(
                        [int(r["percent"]) for r in group],
                        [float(r[k]) for r in group],
                        marker="o",
                        color=f"C{i % 10}",
                        ls=["-", "--", ":"][j],
                        label=f"{name} {pat}",
                    )
        if "coverage" in k:
            ax.axhline(0.9, color="gray", ls=":")
        ax.set(
            xlabel="Missing pixels (%)" if patterns != ["mixed"] else "Mixed masks",
            ylabel=k,
        )
        ax.legend(fontsize=8)
        save(fig, out, k)
    for prefix, levels in [
        ("coverage", [50, 80, 90, 95]),
        ("risk", list(range(10, 101, 10))),
    ]:
        if prefix + "_90" not in keys:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in models:
            for pre in ("", "raw_"):
                group = [
                    r for r in rows if r["model"] == name and pre + prefix + "_90" in r
                ]
                if group:
                    ax.plot(
                        levels,
                        [
                            np.mean([float(r[f"{pre}{prefix}_{l}"]) for r in group])
                            for l in levels
                        ],
                        marker="o",
                        label=name + " " + pre,
                    )
        if prefix == "coverage":
            ax.plot(levels, np.array(levels) / 100, "k:")
        ax.set(
            xlabel="Nominal coverage (%)"
            if prefix == "coverage"
            else "Lowest uncertainty pixels retained (%)",
            ylabel="Measured coverage" if prefix == "coverage" else "MSE",
        )
        ax.legend()
        save(fig, out, prefix)
    pairs = []
    for run in runs[1:]:
        lookup = {r["name"]: r for r in run}
        for pat, pct in sorted({(r["pattern"], r["percent"]) for r in runs[0]}):
            group = [r for r in runs[0] if (r["pattern"], r["percent"]) == (pat, pct)]
            sources = sorted({r["source"] for r in group})
            idx = np.random.default_rng(42).integers(
                len(sources), size=(2000, len(sources))
            )
            for k in metrics[:5]:
                vals = np.array(
                    [
                        np.mean(
                            [
                                float(r[k]) - float(lookup[r["name"]][k])
                                for r in group
                                if r["source"] == s
                            ]
                        )
                        for s in sources
                    ]
                )
                lo, hi = np.percentile(vals[idx].mean(1), [2.5, 97.5])
                pairs.append(
                    dict(
                        first=models[0],
                        second=run[0]["model"],
                        pattern=pat,
                        percent=pct,
                        metric=k,
                        difference=vals.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    if pairs:
        table(out / "paired.csv", pairs)
    if examples:
        opts = [json.loads((d / "run.json").read_text()) for d in dirs]
        root = Path(opts[0]["dataset"])
        split = opts[0]["split"]
        d = root / "scarred" / split
        with (d / "manifest.csv").open() as f:
            manifest = {Path(r["output"]).stem: r for r in csv.DictReader(f)}
        scores = {
            n: np.mean([float(r["MSE"]) for run in runs for r in run if r["name"] == n])
            for n in ids[0]
        }
        ranked = sorted(scores, key=scores.get)
        picks = [ranked[i] for i in [0, len(ranked) // 2, -1]] + [
            r["name"] for r in runs[0] if r["source"] == runs[0][0]["source"]
        ]
        for n in dict.fromkeys(picks):
            r = manifest[n]
            gt = read(root / "clean" / split / Path(r["source"]).name).astype(float)
            panels = [("Target", gt), ("Input", read(d / r["output"]))]
            errs = []
            unc = []
            for model, op in zip(models, opts):
                pred = read(
                    Path(op["recon"] or op["output"] + "/reconstructions")
                    / (n + ".tiff")
                )
                panels.append((model, pred))
                errs.append((model + " error", abs(gt - pred)))
                for k in ("raw_uncertainty", "uncertainty"):
                    if op[k]:
                        unc.append(
                            (model + " " + k, np.load(Path(op[k]) / (n + ".npy")))
                        )
            scale = max(1, np.percentile(np.stack([v for _, v in errs + unc]), 99.5))
            y, x = np.unravel_index(np.argmax(np.hypot(*np.gradient(gt))), gt.shape)
            fig, axes = plt.subplots(
                2, len(panels + errs + unc), figsize=(3 * len(panels + errs + unc), 4)
            )
            for j, (title, img) in enumerate(panels + errs + unc):
                for i, ax in enumerate(axes[:, j]):
                    ax.imshow(
                        img,
                        cmap="gray" if j < len(panels) else "inferno",
                        vmin=0,
                        vmax=65535 if j < len(panels) else scale,
                    )
                    ax.axis("off")
                    if i:
                        ax.set(
                            xlim=(max(0, x - 35), min(299, x + 35)),
                            ylim=(min(199, y + 25), max(0, y - 25)),
                        )
                    else:
                        ax.set_title(title, fontsize=9)
            save(fig, out, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--examples", action="store_true")
    a = p.parse_args()
    compare(a.dirs, a.output, a.examples)
