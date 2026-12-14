"""Checks on response observables and calibration."""

import csv
import unittest

import numpy as np
from ladder_analysis import read
from pair_ladder import D
from response_measure import OUT, evaluate
from response_run import CACHE, MIX, REGIONS, profile


class ResponseTest(unittest.TestCase):
    def test_local_against_ed(self):
        ed = read()[6, 2, 0, 8, 2]
        if (CACHE / "L6_chi768.npz").exists():
            meta, _ = evaluate(CACHE / "L6_chi768.npz")
        else:
            with np.load(OUT / "benchmark.npz") as z:
                meta = dict(z)
        for label, kind in [
            ("W_A", "gramL"),
            ("W_B", "gramR"),
            ("M", "raw"),
            ("C", "cumulant"),
        ]:
            self.assertLess(abs(meta[label] - D @ ed[kind] @ D), 1e-6)

    def test_baseline(self):
        for chi in (256, 512, 768):
            with (
                np.load(OUT.parent / f"long_ladder/L12_chi{chi}.npz") as old,
                np.load(OUT / f"L12_chi{chi}.npz") as new,
            ):
                for name in ("raw", "cumulant", "up", "down", "spin"):
                    np.testing.assert_allclose(
                        old["3_7_" + name], new["matrix_" + name], atol=1.0e-11
                    )

    def test_calibration(self):
        for region in REGIONS:
            self.assertAlmostEqual(profile(region).sum(), 4.0)
        with (OUT / "slopes.csv").open() as f:
            fit = {
                r["area"]: r
                for r in csv.DictReader(f)
                if r["step"] == "0.2" and r["chi"] == "512"
            }
        for label, (a, b) in MIX.items():
            key = label[-1]
            self.assertLess(
                abs(a * float(fit["gap"][key]) + b * float(fit["blocks"][key])), 1.0e-6
            )

    def test_normalization(self):
        with (OUT / "measurements.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 25)
        for row in rows:
            self.assertAlmostEqual(float(row["M"]), float(row["W"]) * float(row["Q"]))
            self.assertLessEqual(float(row["d_share"]), float(row["rank1"]) + 1.0e-10)
            self.assertLessEqual(abs(float(row["Q"])), 1.0)


if __name__ == "__main__":
    unittest.main()
