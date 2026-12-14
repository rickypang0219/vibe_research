"""Independent sign, normalization and response checks for the phase experiment."""

import json
import unittest

import numpy as np
from pair_ladder import hopping
from phase_dmrg import OUT, PairModel
from phase_free import exact, spectrum
from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS


class PhaseTest(unittest.TestCase):
    def test_complex_source_against_eight_site_bdg(self):
        # Entire 4^4-dimensional central bond fits. Independent Nambu diagonalization.
        mu, eta = -0.53, 0.17
        phi = 0.76
        field = eta * np.exp(1j * phi)
        m = PairModel(
            dict(
                lattice="Square",
                Lx=4,
                Ly=2,
                bc_y="open",
                bc_x="open",
                bc_MPS="finite",
                t=1.0,
                U=0.0,
                cons_N="parity",
                cons_Sz="Sz",
                mu=mu,
                fields=(eta, field),
                starts=(0, 2),
            )
        )
        psi = MPS.from_product_state(
            m.lat.mps_sites(),
            ["up", "down", "empty", "up", "down", "empty", "up", "down"],
            bc="finite",
            unit_cell_width=4,
        )
        dmrg.run(
            psi,
            m,
            dict(
                trunc_params=dict(chi_max=256, svd_min=1.0e-13),
                max_E_err=1.0e-12,
                min_sweeps=3,
                max_sweeps=6,
            ),
        )

        def energy(angle):
            h = hopping(4, 1.0) - mu * np.eye(8)
            d = np.array(
                [[0, -1, 1, 0], [-1, 0, 0, 1], [1, 0, 0, -1], [0, 1, -1, 0]]
            ) / np.sqrt(8)
            delta = -eta * np.kron(np.diag([1, np.exp(1j * angle)]), d)
            return (
                np.trace(h)
                + np.linalg.eigvalsh(np.block([[h, delta], [delta.conj().T, -h]]))[
                    :8
                ].sum()
            )

        self.assertAlmostEqual(
            float(m.H_MPO.expectation_value(psi)), energy(phi), places=8
        )
        j = 2 * sum(
            psi.expectation_value_term([(cr, 2 + y), (ann, 4 + y)]).imag
            for cr, ann in [("Cdu", "Cu"), ("Cdd", "Cd")]
            for y in (0, 1)
        )
        eps = 1.0e-4
        self.assertAlmostEqual(
            j, (energy(phi + eps) - energy(phi - eps)) / eps, places=6
        )

    def test_free_spectral_sum(self):
        for name in ("holdW", "holdQ"):
            for v in (-0.15, 0.15):
                s = spectrum(name, v)
                self.assertAlmostEqual(s["static_plus"], s["static_minus"], places=12)

                def energy(phi):
                    return exact(name, v, 0.001, phi)["E"]

                self.assertAlmostEqual(
                    (energy(np.pi) - energy(0)) / 4.0e-6, s["K"], places=6
                )
                self.assertAlmostEqual(energy(0.8), energy(-0.8), places=11)

    def test_fixed_state_chemical_potential(self):
        for area in ("holdQ", "holdW"):
            for v in (-0.15, 0.15):
                ref = spectrum(area, v)
                for frac in (0.25, 0.75):
                    s = spectrum(area, v, frac)
                    self.assertAlmostEqual(
                        s["static_minus"], ref["static_minus"], places=12
                    )

                    def energy(phi):
                        return exact(area, v, 0.0004, phi, s["mu"])["E"]

                    self.assertAlmostEqual(
                        (energy(np.pi) - energy(0)) / 6.4e-7, s["K"], places=6
                    )
                    self.assertAlmostEqual(
                        exact(area, v, 0, 0, s["mu"])["N"], 20.0, places=8
                    )

    def test_phase_derivative(self):
        for area in ("holdW", "holdQ"):
            for v in (-0.15, 0.15):

                def data(phi):
                    return exact(area, v, 0.12, phi)

                eps = 1.0e-4
                self.assertAlmostEqual(
                    data(np.pi / 2)["j"],
                    (data(np.pi / 2 + eps)["E"] - data(np.pi / 2 - eps)["E"]) / eps,
                    places=7,
                )

    def test_current_continuity(self):
        runs = [json.loads(p.read_text()) for p in (OUT / "runs").glob("*sign0.json")]
        self.assertEqual(len(runs), 4)
        for r in runs:
            js = [
                r[n] for n in ("j_source_A", "j_left", "j_cut", "j_right", "j_source_B")
            ]
            self.assertLess(np.ptp(js) / abs(r["j_cut"]), 0.05)
            self.assertLess(abs(r["N"] - 20), 0.05)


if __name__ == "__main__":
    unittest.main()
