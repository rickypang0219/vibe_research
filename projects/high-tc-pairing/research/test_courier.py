"""Tests of response normalization, symmetry indexing and probe separation."""

import json
import unittest

import numpy as np
from courier_analysis import fit, modes
from courier_exact import LEFT, RIGHT, free_field, quadratic, resolvent
from courier_probe import CASES, FLIP, INDICES, OUT, PROBES
from pair_ladder import D, hopping
from phase_free import spectrum
from response_run import profile


class CourierTest(unittest.TestCase):
    def test_free_against_fock(self):
        exact = resolvent(0.0)
        ref = quadratic(hopping(4, 1.0), 3, LEFT, RIGHT)
        for key in ("remove", "add", "M", "K"):
            np.testing.assert_allclose(exact[key], ref[key], atol=1.0e-9)

    def test_free_induced_pairs(self):
        for area, v in CASES:
            h = hopping(12, 1.0) + np.diag(v * profile(area).ravel())
            blocks = ([6, 7, 8, 9], [16, 17, 14, 15])
            linear = quadratic(h, 10, *blocks)["K"]
            direct = free_field(h, 10, *blocks, 1.0e-4)
            np.testing.assert_allclose(linear, direct, atol=1e-8)

    def test_transfer(self):
        for area, v in CASES:
            with np.load(OUT / f"{area}_{-v:+.2f}.npz") as z:
                u = z["vectors"][:, 0].copy()
            for key in ["swap", "no_diagonal"]:
                rec = json.loads(
                    (
                        OUT / "transfer" / f"{area}_{v:+.2f}_{key}_0.04_288.json"
                    ).read_text()
                )
                if key == "no_diagonal":
                    u[[3, 5]] = 0
                np.testing.assert_allclose(
                    rec["source"], u / np.linalg.norm(u), atol=1e-10
                )
                self.assertAlmostEqual(np.linalg.norm(rec["source"]), 1.0)
                self.assertEqual((rec["eta"], rec["chi"]), (0.04, 288))

    def test_prior_d_projection(self):
        for area, v in CASES:
            h = hopping(12, 1.0) + np.diag(v * profile(area).ravel())
            q = quadratic(h, 10, [6, 7, 8, 9], [16, 17, 14, 15])
            ref = spectrum(area, v)
            for k, prev in [
                ("remove", "K_minus"),
                ("add", "K_plus"),
                ("M", "static_minus"),
                ("K", "K"),
            ]:
                self.assertAlmostEqual(D @ q[k] @ D, ref[prev], places=11)

    def test_reconstruction(self):
        rng = np.random.default_rng(931)
        z = rng.normal(size=(10, 10))
        a = z + z.T
        m = a + a[np.ix_(FLIP, FLIP)]
        rows = {str(i): dict(response=m[:, i], source=np.eye(10)[i]) for i in INDICES}
        raw, k = fit(rows)
        np.testing.assert_allclose(raw, m)
        np.testing.assert_allclose(k, m)
        e, u = modes(k)
        np.testing.assert_allclose((u * e) @ u.T, k, atol=1e-12)

    def test_separate_predictions(self):
        files = [json.loads(p.read_text()) for p in (OUT / "runs").glob("*.json")]
        for area, v in CASES:
            records = {r["key"]: r for r in files if (r["area"], r["v"]) == (area, v)}
            self.assertEqual(
                set(records),
                set(map(str, INDICES)) | {"d", "extended_s", "test0", "test1"},
            )
            _, k = fit({key: r for key, r in records.items() if key.isdigit()})
            for key in ("d", "extended_s", "test0", "test1"):
                r = records[key]
                self.assertGreater(np.count_nonzero(r["source"]), 1)
                np.testing.assert_allclose(r["source"], PROBES[key], atol=1e-10)
                self.assertTrue(np.isfinite(k @ r["source"]).all())


if __name__ == "__main__":
    unittest.main()
