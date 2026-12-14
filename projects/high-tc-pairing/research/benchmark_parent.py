# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Test whether local alignment implies strong transmission on a clean ladder."""

import argparse
import csv
from pathlib import Path

import numpy as np
from benchmark_log import report
from geometry_spectrum import lanczos, sector
from pair_ladder import PAIRS, D, pair_states
from scipy.sparse.linalg import LinearOperator

OUT = Path(__file__).with_name("benchmarks")
SIGN = np.array([1, -1, -1, 1])
BIPARTITE = np.array([SIGN[i] * SIGN[j] for i, j in PAIRS])
NN = np.flatnonzero(D)


def ang(a: np.ndarray, b: np.ndarray) -> float:
    return np.degrees(
        np.arctan2(
            np.linalg.norm(a - (a @ b) / (b @ b) * b), abs(a @ b) / np.linalg.norm(b)
        )
    )


def jac(H: LinearOperator, source: np.ndarray, ref: float) -> float:
    rule = lanczos(H, source, 112)

    def compute(k: int) -> float:
        e, w = rule(k)
        assert e.min() > ref
        return w @ (1 / (e - ref))

    a, b = compute(80), compute(112)
    assert abs(a - b) < 1e-7
    return b


def run(n: int, U: float = 8) -> None:
    site = np.zeros(12)
    _, ops, e, psi = sector(6, n, U, site)
    lo = sector(6, n - 1, U, site)
    hi = sector(6, n + 1, U, site)
    mu = (hi[2] - lo[2]) / 4
    cost = (hi[2] + lo[2]) / 2 - e
    assert cost > 0
    weights = []
    even = odd = 0.0
    for sign, (H, _, _eg, g), ops2 in [(-1, lo, ops), (1, hi, [m.T for m in hi[1]])]:
        state = psi.reshape(ops[0].shape[1], -1)
        vals = []
        for i in range(5):
            v = pair_states(ops2, state, list(range(2 * i, 2 * i + 4)))
            vals.append(v @ g)
            if i == 0:
                left = D @ v
            if i == 4:
                right = D @ v
        weights.append(np.stack(vals))
        even += jac(H, (left + right) / np.sqrt(2), e + 2 * sign * mu)
        odd += jac(H, (left - right) / np.sqrt(2), e + 2 * sign * mu)
    rows = []
    for i, (m, p) in enumerate(zip(*weights, strict=True)):
        w = np.column_stack((m, p))
        s = np.linalg.svd(w, compute_uv=False)
        rows.append(
            dict(
                U=U,
                N=2 * n,
                i=i,
                theta=ang(m, p),
                nn_angle=ang(m[NN], p[NN]),
                ph_error=min(
                    np.linalg.norm(m - BIPARTITE * p), np.linalg.norm(m + BIPARTITE * p)
                )
                / np.linalg.norm(m),
                rank1=s[0] ** 2 / (s @ s),
                minus=np.linalg.norm(m),
                plus=np.linalg.norm(p),
                cost=cost,
                even=even,
                odd=odd,
                local_d=(even + odd) / 2,
                cross_d=(even - odd) / 2,
                normalized=(even - odd) / (even + odd),
            )
        )
    np.savez_compressed(
        OUT / f"ladder_N{2 * n}_U{U}.npz", minus=weights[0], plus=weights[1]
    )
    with (OUT / f"ladder_N{2 * n}_U{U}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    report(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="+")
    p.add_argument("--U", type=int, default=8)
    args = p.parse_args()
    for n in args.n:
        run(n, args.U)
