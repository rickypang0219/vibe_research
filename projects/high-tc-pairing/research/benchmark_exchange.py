# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Does d symmetry survive loss of the finite-cluster binding signal?"""

import numpy as np
from benchmark_bonds import removal, symmetry
from benchmark_log import report
from benchmark_score import write
from benchmark_square import CACHE, Basis, cache


def compare(J: float) -> dict:
    def get(n: int) -> tuple[float, float, np.ndarray]:
        if n != 16:
            cache(n, J)
        # At full filling H is exactly proportional to J.
        with np.load(CACHE / f"N{n}_J{0.3 if n == 16 else J}.npz") as f:
            e = f["energy"] * (J / 0.3 if n == 16 else 1.0)
            return e[0], e[1] - e[0], f["state"]

    e, g, w = get(14)
    ep, _, v = get(16)
    e1, _, _ = get(15)
    a = removal(Basis(4, 16), v) @ w
    return dict(
        J=J,
        E14=e,
        E15=e1,
        E16=ep,
        gap14=g,
        binding=2 * e1 - e - ep,
        norm=np.linalg.norm(a),
        **symmetry(a),
    )


if __name__ == "__main__":
    rows = []
    for j in (0.15, 0.3, 0.45):
        rows.append(compare(j))
        report(rows[-1])
    write("exchange", rows)
