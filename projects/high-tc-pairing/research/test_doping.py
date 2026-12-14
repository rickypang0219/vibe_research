"""Direct checks of signs and normalizations, plus integrity of cached runs."""

import json
import unittest

import numpy as np
from doping_analysis import (
    CASES,
    OUT,
    direct,
    free,
    lowest,
    parity_parts,
    spectra,
    summary,
    transition,
)
from doping_poles import amplitudes
from doping_run import D, F, load, mu_mid, potential, product
from pair_ladder import basis, ground, pair_states
from response_run import profile
from scipy.sparse import csr_matrix


def convert(psi, sites, n):
    # Convert the all-up then all-down Fock basis to the local site order
    # (0,up,down,up-down), accounting for the crossed orbitals.
    states = basis(sites, n)
    tensor = np.zeros((4,) * sites)
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            signs = sum((b >> k & 1) * (a >> (k + 1)).bit_count() for k in range(sites))
            loc = tuple((a >> k & 1) + 2 * (b >> k & 1) for k in range(sites))
            tensor[loc] = psi[i, j] * (-1) ** signs
    mats = []
    width = 1
    for _ in range(sites - 1):
        u, s, v = np.linalg.svd(tensor.reshape(width * 4, -1), full_matrices=False)
        take = s > 1.0e-13
        a = u[:, take].reshape(width, 4, -1)
        mats.append([csr_matrix(a[:, p, :]) for p in range(4)])
        width = take.sum()
        tensor = s[take, None] * v[take]
    mats.append([csr_matrix(tensor[:, p : p + 1]) for p in range(4)])
    return mats


class TestDoping(unittest.TestCase):
    def test_fock_signs(self):
        lo, _, _ = ground(3, 2, 8.0, 1.0)
        hi, ops, _ = ground(3, 3, 8.0, 1.0)
        m = amplitudes(convert(lo, 6, 2), convert(hi, 6, 3))
        for r in (0, 1):
            v = pair_states(ops, hi, list(range(2 * r, 2 * r + 4))) @ lo.ravel()
            np.testing.assert_allclose(v, m[r], atol=1.0e-10)

    def test_geometry(self):
        np.testing.assert_allclose(potential(18)[3:15], 0.15 * profile("holdW"))
        for L in (12, 18):
            np.testing.assert_array_equal(potential(L), potential(L)[::-1])
            for n in range(2 * L - 8, 2 * L + 1):
                state = product(L, n)
                self.assertEqual(state.count("empty"), 2 * L - n)
                self.assertEqual(state.count("up") - state.count("down"), n % 2)

    def test_parity(self):
        for L, n in CASES:
            for r in (4, 6):
                a, c = direct(L, n, r)
                p = parity_parts(L, n, r, mu_mid(L, n), D @ a[:, 0], D @ c[:, 0])
                self.assertAlmostEqual(p["low_cross"], D @ sum(lowest(L, n, r)) @ D)
                self.assertAlmostEqual(
                    p["cross_residual"], (p["rest_even"] - p["rest_odd"]) / 2
                )
                self.assertGreater(min(p["rest_even"], p["rest_odd"]), 0)
                self.assertEqual(transition(L, n).shape, (L - 1, 10))
                for local, remote in [(a, c), free(L, n, r)]:
                    rec = summary(local, remote)
                    self.assertTrue(0 < rec["sigma1"] < 1)
                    self.assertLessEqual(abs(rec["norm_dd"]), rec["sigma1"] + 1e-9)

    def test_center(self):
        for L, n in CASES:
            energies = [load(L, n + m, 256)["energy"] for m in [-2, 0, 2]]
            u = mu_mid(L, n)
            self.assertAlmostEqual(energies[0] + 2 * u, energies[2] - 2 * u)
            self.assertGreater(min(spectra(L, n)), 0)
            for chi in (256, 384):
                for m in [-2, 0, 1, 2]:
                    rec = load(L, n + m, chi)
                    self.assertAlmostEqual(rec["N"], n + m)
                    self.assertAlmostEqual(rec["Sz"], ((n + m) % 2) / 2)

    def test_currents(self):
        for n in (18, 20, 22):
            r = json.loads((OUT / f"current_N{n}.json").read_text())
            self.assertEqual((r["n"], r["sign"], r["chi"]), (n, 0, 256))
            self.assertAlmostEqual(r["mu"], mu_mid(12, n))
            flux = [
                r[k] for k in ["j_cut", "j_left", "j_right", "j_source_A", "j_source_B"]
            ]
            self.assertLess(np.ptp(flux) / abs(r["j_cut"]), 0.02)

    def test_runs(self):
        for L, n in [(12, 18), (12, 20), (12, 22), (18, 30)]:
            for key, x in [("d", D), ("F", F)]:
                for r in (4, 6):
                    rec = load(L, n, 288, key, r, 0.04)
                    np.testing.assert_allclose(rec["source"], x * 0.04, atol=1e-11)
                    self.assertEqual(2 * rec["start"] + r, L - 2)
                    self.assertAlmostEqual(rec["mu"], mu_mid(L, n))
                    self.assertLess(abs(rec["N"] - n), 0.02)
                    self.assertEqual(np.shape(rec["response"]), (L - 1, 10))
                    self.assertLess(rec["norm_error"], 1.0e-9)


if __name__ == "__main__":
    unittest.main()
