from math import log2
from unittest import TestCase

import polars as pl

from analyze import compute_kernel, measure_alignment, measure_information
from simulate import STEPS, TRAIN


class TestAnalysis(TestCase):
    def test_conditional_bits(self) -> None:
        states = pl.DataFrame(
            {
                "bid": [2, 2],
                "ask": [3, 3],
                "db": [4, 8],
                "da": [2, 4],
                "path": [TRAIN] * 2,
            }
        )
        info = measure_information(compute_kernel(states, "random", 4), 1)

        def binary(p: float) -> float:
            return -p * log2(p) - (1 - p) * log2(1 - p)

        self.assertAlmostEqual(info["depth_bits"], binary(1 / 16) - binary(1 / 8) / 2)

    def test_size_switch_identity(self) -> None:
        states = pl.DataFrame(
            {
                "bid": [2] * 5,
                "ask": [5] * 5,
                "db": [1, 2, 3, 4, 5],
                "da": [4, 3, 3, 2, 1],
            }
        )
        fixed = compute_kernel(states, "fixed", 7)
        random = compute_kernel(states, "random", 7)
        for i, (bid, ask, db, da) in enumerate(states.iter_rows()):
            change = (
                random["up"][i] + random["down"][i] - fixed["up"][i] - fixed["down"][i]
            )
            expected = (
                (8 - ask) * ((da == 3) - (da == 2)) + bid * ((db == 3) - (db == 2))
            ) / 28
            self.assertAlmostEqual(change, expected)

    def test_endpoint_swap_excludes_path_boundaries(self) -> None:
        frame = pl.DataFrame(
            {
                "path": [TRAIN] * STEPS + [TRAIN + 1] * STEPS,
                "event": list(range(1, STEPS + 1)) * 2,
                "bid": [10] * STEPS + [20] * STEPS,
                "ask": [11] * STEPS + [21] * STEPS,
                "db": [3] * (2 * STEPS),
                "da": [1] * (2 * STEPS),
            }
        )
        results = measure_alignment(frame, 16)
        self.assertEqual(results["coverage"].to_list(), [1.0, 1.0])
        self.assertEqual(results["alignment"].to_list(), [0.0, 0.0])
        self.assertEqual(results["control"].to_list(), [1.0, -1.0])
