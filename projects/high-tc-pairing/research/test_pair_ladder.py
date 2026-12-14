"""Independent Fock-space checks against the earlier four-site calculation."""

import unittest

import numpy as np
import pair_ladder as ladder
import plaquette_pair as ref


class LadderTest(unittest.TestCase):
    def test_against_explicit_fermion_signs(self):
        # Order our 2x2 sites cyclically as in the independent reference.
        block = [0, 2, 3, 1]
        for u in (2, 8):
            psi, ops, info = ladder.ground(2, 2, u, 1.0)
            rows = ladder.pair_states(ops, psi, block)
            states, spectrum = ref.solve(4, u)
            energy, vec = spectrum[0]
            self.assertAlmostEqual(energy, info["energy"], places=10)
            direct = np.zeros((10, 256))
            for k, (i, j) in enumerate(ref.PAIRS):
                for v, s in zip(vec, states):
                    for a, b in [(i, j), (j, i)]:
                        final, sign = ref.act(s, [(a, False), (b + 4, False)])
                        direct[k, final] += sign * v / np.sqrt(2 * (1 + (i == j)))
            np.testing.assert_allclose(rows @ rows.T, direct @ direct.T, atol=1e-11)

    def test_free_wick(self):
        for holes in (0, 2):
            _, blocks = next(ladder.measure(4, holes, 0))
            self.assertLess(np.linalg.norm(blocks["cumulant"]), 1e-10)

    def test_restart(self):
        psi, _, meta = ladder.ground(4, 3, 8, 1.0)
        other, _, other_meta = ladder.ground(4, 3, 8, 1.0, seed=222)
        self.assertAlmostEqual(abs(np.vdot(psi, other)), 1.0, places=10)
        self.assertAlmostEqual(meta["energy"], other_meta["energy"], places=10)


if __name__ == "__main__":
    unittest.main()
