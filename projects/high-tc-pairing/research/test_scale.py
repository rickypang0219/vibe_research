"""Checks on response conventions and on the two-level projection."""

import unittest

import numpy as np
from courier_probe import OUT as PREVIOUS
from scale_analysis import (
    REV,
    D,
    F,
    distances,
    get,
    group,
    hierarchy,
    measured,
    metric,
    reference,
    strength,
)
from scale_merge import KEYS, vector


class ScaleTest(unittest.TestCase):
    def test_free(self):
        k = reference()
        with np.load(PREVIOUS / "holdW_+0.15.npz") as z:
            np.testing.assert_allclose(REV @ k[7, 3], z["free"], atol=1e-11)
        for rec in distances(k, 0):
            self.assertTrue(0 < rec["s1"] <= 1)
            self.assertGreater(rec["joint_min"], 0)

    def test_metric_invariance(self):
        rng = np.random.default_rng(197)
        w = rng.normal(size=(11, 14))
        gram = w @ w.T
        a, b, c = gram[:5, :5], gram[5:, 5:], gram[5:, :5]
        s, x, y = metric(a, b, c)
        self.assertAlmostEqual(strength(a, b, c, x, y), s[0])
        p = rng.normal(size=a.shape)
        q = rng.normal(size=b.shape)
        ss, _, _ = metric(p.T @ a @ p, q.T @ b @ q, q.T @ c @ p)
        np.testing.assert_allclose(s, ss, atol=1e-10)
        with self.assertRaises(ValueError):
            metric(-a, b, c)

    def test_reflection(self):
        np.testing.assert_array_equal(REV @ D, D)
        np.testing.assert_array_equal(REV @ REV, np.eye(10))
        self.assertAlmostEqual(np.linalg.norm(F), 1)
        self.assertAlmostEqual(vector("even") @ vector("odd"), 0)

    def test_calibration(self):
        raw, k = measured()
        with np.load(PREVIOUS / "holdW_+0.15.npz") as z:
            np.testing.assert_allclose(REV @ raw[7, 3], z["raw"], atol=1.0e-5)
            np.testing.assert_allclose(REV @ k[7, 3], z["K"], atol=1.0e-5)
        for r in distances(k, 8):
            self.assertGreater(r["joint_min"], 0)
            self.assertLessEqual(
                max(r["capture"], r["capture_d"]), r["capture_both"] + 1e-10
            )
            self.assertLessEqual(r["capture_both"], 1 + 1e-10)

    def test_nested_bound(self):
        for k, U in [(reference(), 0), (measured()[1], 8)]:
            h = {r["basis"]: r for r in hierarchy(k, U)}
            self.assertTrue(0 < h["F"]["s1"] <= h["both"]["s1"] <= h["all"]["s1"] <= 1)
            a, b, c = group(k, [1, 3], [9, 7])
            for key, label in [("best", "all"), ("learned", "F")]:
                x = vector(key, k)
                self.assertAlmostEqual(abs(strength(a, b, c, x, x)), h[label]["s1"])

    def test_independent_fields(self):
        for key in KEYS:
            data = get(1, key, 0.04, 288)
            np.testing.assert_allclose(data["source"], vector(key), atol=1e-9)
            self.assertEqual(np.shape(data["response"]), (11, 10))
            self.assertLess(data["norm_error"], 1e-9)


if __name__ == "__main__":
    unittest.main()
