"""Check the supplied DMRG observables against independent ED results."""

import unittest

import numpy as np
from ladder_analysis import read
from ladder_correlations import OUT, wick_both
from pair_ladder import wick


class LongLadderTest(unittest.TestCase):
    def test_wick_spin_symmetric(self):
        g = np.random.default_rng(182).normal(size=(4, 4))
        np.testing.assert_allclose(wick_both(g, g), wick(g), atol=1.0e-13)

    def test_six_rung_benchmark(self):
        ed = read()
        with np.load(OUT / "L6_chi768.npz") as z:
            self.assertLess(abs(z["energy"] + 7.802215750673146), 1.0e-7)
            for buffer in range(3):
                for kind in ("raw", "cumulant"):
                    got = z[f"0_{buffer + 2}_{kind}"]
                    delta = got - ed[6, 2, 0, 8, buffer][kind]
                    self.assertLess(np.linalg.norm(delta), 2.0e-6)

    def test_sector_and_shapes(self):
        for length, chi in [(6, 768), (12, 768), (18, 512)]:
            with np.load(OUT / f"L{length}_chi{chi}.npz") as z:
                self.assertAlmostEqual(z["density"].sum(), 5 * length / 3)
                self.assertAlmostEqual(z["sz"].sum(), 0.0)
                for x in range(length - 3):
                    for y in range(x + 2, length - 1):
                        key = f"{x}_{y}_"
                        c = z[key + "cumulant"]
                        self.assertEqual(c.shape, (10, 10))
                        np.testing.assert_allclose(
                            c,
                            z[key + "raw"] - wick_both(z[key + "up"], z[key + "down"]),
                            atol=1e-12,
                        )


if __name__ == "__main__":
    unittest.main()
