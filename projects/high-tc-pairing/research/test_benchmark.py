"""Physics identities and independent consistency checks for the benchmark tables."""

import unittest

import numpy as np
from benchmark_bonds import permutations, removal, symmetry
from benchmark_score import fields, predict, read
from benchmark_square import OUT, Basis, bonds
from benchmark_time import kernel


class Checks(unittest.TestCase):
    def test_small_square(self) -> None:
        b = Basis(2, 4)
        E, V = np.linalg.eigh(b.matrix(0.3).toarray())
        self.assertAlmostEqual(E[0], -0.9)
        self.assertAlmostEqual(np.linalg.norm(removal(b, V[:, 0])) ** 2, 3.0)
        for n in [2, 3, 4]:
            H = Basis(2, n).matrix(0.3).toarray()
            np.testing.assert_allclose(H, H.T)

    def test_adjoint(self) -> None:
        rng = np.random.default_rng(173)
        for n in (2, 4):
            b = Basis(2, n)
            x = rng.normal(size=b.size)
            y = rng.normal(size=Basis(2, n - 2).size)
            np.testing.assert_allclose(
                removal(b, x) @ y, removal(b, y, adjoint=True) @ x, atol=1e-12
            )

    def test_energy(self) -> None:
        a = np.load(OUT / "square.npz")
        energy = -4 * sum(a["rho"][i, j] for i, j in bonds(4)) - 0.3 * np.trace(
            a["Gram"]
        )
        self.assertAlmostEqual(
            energy, read(OUT / "square_energies.csv")["energy"][1], places=9
        )

    def test_reciprocity_and_lanczos(self) -> None:
        a = np.load(OUT / "square.npz")
        b = np.load(OUT / "square_full.npz")
        V = fields(a, b)
        for k in ("plus", "minus", "K"):
            m = b[k]
            self.assertGreater(np.linalg.eigvalsh(m).min(), -1e-10)
            for p in permutations(4):
                np.testing.assert_allclose(m, m[np.ix_(p, p)], atol=1e-10)
        for row in read(OUT / "square_response.csv"):
            v = V[row["field"]]
            for k in ("plus", "minus"):
                self.assertAlmostEqual(v @ b[k] @ v, row[k], places=9)

    def test_time_integral(self) -> None:
        data = dict(np.load(OUT / "time.npz"))
        np.testing.assert_allclose(
            kernel(data, None), np.load(OUT / "square_full.npz")["K"], atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            kernel(data, 0, sector=12),
            np.load(OUT / "square.npz")["Gram"],
            atol=1e-9,
            rtol=0,
        )
        for t, sign in [(0, 1), (0.05, -1), (1, -1), (4, -1), (8, -1), (16, -1)]:
            m = kernel(data, t)
            self.assertAlmostEqual(
                symmetry(np.linalg.eigh(m)[1][:, -1])["rotation"], sign
            )
            np.testing.assert_allclose(m, kernel(data, t, 72), atol=1e-10, rtol=0)

    def test_forecast(self) -> None:
        # Two distinct decay rates must be exact with two modes.
        def C(t: float) -> np.ndarray:
            return np.diag(np.exp(-np.array([0.2, 3]) * t))

        v = np.ones(2)
        for m in (8, 16, 32):
            row = predict(C, v, 2, m)
            self.assertLess(row["relative_C_error"], 1e-10)
            self.assertLess(abs(row["state_error_sq"]), 1e-10)
            self.assertGreater(predict(C, v, 1, m)["relative_C_error"], 0.001)

    def test_parent(self) -> None:
        half = read(OUT / "ladder_N12_U8.csv")
        doped = read(OUT / "ladder_N10_U8.csv")
        self.assertLess(max(half["ph_error"]), 1e-8)
        self.assertLess(max(half["nn_angle"]), 1e-6)
        self.assertGreater(doped[0]["cross_d"] / half[0]["cross_d"], 600)

    def test_film(self) -> None:
        table = read(OUT / "dome.csv")
        np.testing.assert_allclose(
            table["film"], np.array([21.1, 23.8, 27.2, 26.3, 14.8]) / 27.2
        )
        for row in read(OUT / "errors.csv"):
            self.assertAlmostEqual(
                row["MAE_pp"], np.abs(table["film"] - table[row["model"]]).mean() * 100
            )

    def test_exchange(self) -> None:
        x = read(OUT / "exchange.csv")
        np.testing.assert_allclose(x["rotation"], -1)
        np.testing.assert_allclose(2 * x["E15"] - x["E14"] - x["E16"], x["binding"])
        self.assertLess(x[0]["binding"], 0)
        self.assertGreater(x[-1]["binding"], 0)


if __name__ == "__main__":
    unittest.main()
