"""Portable CPU checks. Run python -m unittest src.test_phase1."""

import unittest
import numpy as np
from .generate_phase1_dataset import mask, order
from .evaluate_phase1 import interpolate, compute_metrics, inputs


class PhaseOne(unittest.TestCase):
    def test_masks(self):
        for pattern in ["random_rows", "regular_rows", "pixel_runs"]:
            prev = np.zeros((200, 300), bool)
            for n in range(6000, 60000, 6000):  # 10-90 % in 10 % steps
                m = mask(order(pattern, 2), n)
                self.assertEqual(m.sum(), n)
                np.testing.assert_array_equal(m, mask(order(pattern, 2), n))
                if pattern != "regular_rows":
                    self.assertTrue(m[prev].all())
                if pattern != "pixel_runs":
                    self.assertTrue((m == m[:, 0:1]).all())
                prev = m

    def test_regular_rows_levels(self):
        for k in range(20, 200, 20):
            rows = np.flatnonzero(mask(None, k * 300)[:, 0])
            self.assertEqual(len(rows), k)
            gaps = np.diff(rows)
            self.assertLessEqual(gaps.max() - gaps.min(), 1)

    def test_metrics(self):
        x = np.arange(60000).reshape(200, 300) / 65535.0
        m = mask(None, 12000)
        out = compute_metrics(x, x, m, data_range=1.0)
        self.assertEqual(out["MSE"], 0)
        self.assertEqual(out["SSIM"], 1)
        y = x.copy()
        y[m] += 0.01
        self.assertAlmostEqual(compute_metrics(x, y, m, data_range=1.0)["MSE"], 0.0001)

    def test_inputs(self):
        from pathlib import Path

        for split in ("validation", "test"):
            name, x, m, _, _ = next(inputs(Path("dataset/phase1_v2"), split))
            self.assertTrue((x[m] == 0).all())
            np.testing.assert_array_equal(interpolate(x, m)[~m], x[~m])
