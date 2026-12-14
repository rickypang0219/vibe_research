import contextlib
import csv
import io
import json
import unittest

import numpy as np
from courier_exact import resolvent
from doping_analysis import D, lowest
from geometry_analysis import angle, frame, rotation
from geometry_probe import OUT, path, shapes
from geometry_spectrum import spectrum


class GeometryTest(unittest.TestCase):
    def test_projective(self):
        u, s, w = frame(12, 20, 3)
        self.assertAlmostEqual(angle(u[:, 0], -u[:, 0]), 0.0, places=5)
        np.testing.assert_allclose((u * s**2) @ u.T, w @ w.T, atol=1e-11)
        np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-12)

    def test_angles(self):
        rng = np.random.default_rng(39)
        for _ in range(100):
            a = rng.standard_normal((8, 10))
            est = a + rng.normal(scale=0.05, size=a.shape)
            rec = rotation(a, est)
            self.assertLessEqual(rec["observed_deg"], rec["bound_deg"] + 1e-7)

    def test_probe(self):
        for r in [4, 6]:
            v = shapes(r)["null"]
            self.assertAlmostEqual(v @ v, 1.0)
            for p in lowest(12, 20, r):
                self.assertLess(np.linalg.norm(p @ v), 1e-12)
            for sign in [-1, 1]:
                for name, x in shapes(r).items():
                    rec = json.loads(path(r, name, sign, 0.04, 288).read_text())
                    self.assertAlmostEqual(np.linalg.norm(rec["source"]), 0.04)
                    y = np.array(rec["left"]) + sign * np.array(rec["right"])
                    self.assertAlmostEqual(x @ y / np.sqrt(2), rec["scalar"])
                    self.assertLess(rec["mirror"], 0.005)

    def test_small_spectrum(self):
        with contextlib.redirect_stdout(io.StringIO()):
            _, summ = spectrum(4, 3, 8.0, np.zeros(8), steps=96)
        for sector, key in [(-1, "remove"), (1, "add")]:
            chi = sum(r["parity"] * r["chi"] / 2 for r in summ if r["sector"] == sector)
            self.assertAlmostEqual(chi, D @ resolvent(8.0)[key] @ D, places=8)

    def test_interaction(self):
        files = list(OUT.glob("*_U*.csv"))
        self.assertEqual(len(files), 19)
        for f in files:
            with f.open() as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), 5)
            angles = [float(r["angle"]) for r in rows]
            np.testing.assert_allclose(angles, angles[::-1], atol=1e-6)
            if rows[0]["U"] == "0" and rows[0]["N"] != "4":
                np.testing.assert_allclose(angles, 90.0, atol=1e-6)
            for r in rows:
                a, b, c = [float(r[key]) for key in ["minus", "plus", "overlap2"]]
                ratio = (a * b) ** 2 * (1 - c) / (a * a + b * b) ** 2
                q = float(r["rank1"])
                self.assertAlmostEqual(q * (1 - q), ratio, places=10)

    def test_nested(self):
        with (OUT / "links.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 16)
        for r in data:
            for a, b in [
                ("local", "in_plane"),
                ("normalized", "norm_plane"),
                ("free_local", "free_plane"),
            ]:
                self.assertLessEqual(float(r[a]), float(r[b]) + 1e-10)
                self.assertLessEqual(float(r[b]), 1 + 1e-10)
        with (OUT / "spectrum.csv").open() as f:
            s = list(csv.DictReader(f))
        self.assertEqual(len(s), 4)
        for r in s:
            self.assertLess(float(r["change"]), 1e-8)
            self.assertGreaterEqual(float(r["chi"]) + 1e-8, float(r["ground"]))


if __name__ == "__main__":
    unittest.main()
