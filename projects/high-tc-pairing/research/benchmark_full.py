# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Reconstruct every nearest-neighbour response column by resolvent and D4 orbit."""

import numpy as np
from benchmark_bonds import permutations, removal, symmetry
from benchmark_log import report
from benchmark_square import CACHE, OUT, Basis
from scipy.sparse.linalg import LinearOperator, cg


def group() -> list[np.ndarray]:
    rot, mirror = map(np.asarray, permutations(4))
    g = []
    p = np.arange(24)
    for _ in range(4):
        g.extend([p, mirror[p]])
        p = rot[p]
    return g


def calculate(n: int, g: np.ndarray, ref: float) -> np.ndarray:
    plus = n == 16
    ops = removal(Basis(4, 16 if plus else 14), g, adjoint=plus)
    h = Basis(4, n).matrix(0.3)
    op = LinearOperator(h.shape, matvec=lambda x: h @ x - ref * x, dtype=float)
    out = np.zeros((24, 24))
    num = np.zeros(24)
    for i in range(24):
        if num[i]:
            continue
        v = ops[i]
        x, info = cg(op, v, rtol=1.0e-10, atol=1e-13)
        res = np.linalg.norm(op @ x - v)
        assert info == 0 and res < 1e-8
        c = ops @ x
        for p in group():
            out[p, p[i]] += c
            num[p[i]] += 1
        report(n, i, res)
    out /= num
    defect = np.linalg.norm(out - out.T) / np.linalg.norm(out)
    report(n, "reciprocity", defect)
    assert defect < 1.0e-7
    return (out + out.T) / 2


def main() -> None:
    def get(n: int) -> tuple[float, np.ndarray]:
        with np.load(CACHE / f"N{n}_J0.3.npz") as z:
            return z["energy"][0], z["state"]

    e, g = get(14)
    mu = (get(16)[0] - get(12)[0]) / 4
    plus = calculate(16, g, e + 2 * mu)
    minus = calculate(12, g, e - 2 * mu)
    K = plus + minus
    values, vec = np.linalg.eigh(K)
    report(values, symmetry(vec[:, -1]))
    with np.load(OUT / "square.npz") as z:
        a, b = z["N16_to_14"], z["N14_to_12"]
        low = np.linalg.svd(np.column_stack([a, b]), full_matrices=False)[0][:, 0]
    report(
        "squared overlap",
        (vec[:, -1] @ low) ** 2,
        "captured",
        low @ K @ low / values[-1],
    )
    np.savez_compressed(
        OUT / "square_full.npz",
        plus=plus,
        minus=minus,
        K=K,
        eigenvalues=values,
        vectors=vec,
        low=low,
    )


if __name__ == "__main__":
    main()
