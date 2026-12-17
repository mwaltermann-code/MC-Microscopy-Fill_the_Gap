"""Exact training masks and fixed, balanced checkpoint validation."""

from collections import Counter

import numpy as np

from benchmark.src.generate_phase1_dataset import mask, order

PATTERNS = ("regular_rows", "random_rows", "pixel_runs")


def controlled_mask(seed, low, high):
    rng = np.random.default_rng(seed)
    label = PATTERNS[int(rng.integers(3))]
    percent = int(rng.integers(round(100 * low), round(100 * high) + 1))
    result = mask(order(label, int(rng.integers(2**32))), 600 * percent)
    if label == "regular_rows":
        result = np.roll(result, int(rng.integers(200)), axis=0)
    return label, result


def subset(rows, fractions):
    expected = Counter({(label, p): 52 for label in PATTERNS for p in fractions})
    selected = [r for r in rows if round(100 * float(r["coverage"])) in fractions]
    counts = Counter((r["label"], round(100 * float(r["coverage"]))) for r in selected)
    unique = {(r["label"], r["coverage"], r["source"]) for r in selected}
    if (
        counts != expected
        or len(unique) != len(selected)
        or any(r["split"] != "validation" for r in selected)
    ):
        raise ValueError(
            "Expected 52 different validation sources per pattern and fraction"
        )
    return selected
