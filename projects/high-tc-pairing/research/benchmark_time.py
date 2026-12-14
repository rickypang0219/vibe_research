# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Imaginary-time pair propagation via Krylov quadrature."""

from collections.abc import Iterator

import numpy as np
from benchmark_bonds import removal, symmetry
from benchmark_full import group
from benchmark_log import report
from benchmark_square import CACHE, OUT, Basis
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix


def resolve(
    H: csr_matrix, ops: np.ndarray, i: int, steps: int
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    scale = np.linalg.norm(ops[i])
    q = ops[i] / scale
    prev = 0.0
    a, b, columns = [], [], []
    for k in range(steps):
        columns.append(ops @ q)
        w = H @ q - prev
        al = q @ w
        w -= al * q
        a.append(al)
        beta = np.linalg.norm(w)
        if k == steps - 1 or beta < 1.0e-13:
            break
        b.append(beta)
        prev, q = beta * q, w / beta
    for length in [72, steps]:
        m = min(length, len(a))
        e, u = eigh_tridiagonal(a[:m], b[: m - 1])
        coeff = (np.stack(columns[:m], axis=1) @ u) * (scale * u[0])
        yield length, e, coeff


def build() -> None:
    def get(n: int) -> tuple[float, np.ndarray]:
        with np.load(CACHE / f"N{n}_J0.3.npz") as z:
            return z["energy"][0], z["state"]

    e, g = get(14)
    mu = (get(16)[0] - get(12)[0]) / 4
    save = {}
    for n in [16, 12]:
        plus = n == 16
        ops = removal(Basis(4, 16 if plus else 14), g, adjoint=plus)
        h = Basis(4, n).matrix(0.3)
        seen = set()
        for i in range(24):
            if i in seen:
                continue
            seen.update(p[i] for p in group())
            for steps, energies, coeff in resolve(h, ops, i, 104):
                gap = energies - e - (2 if plus else -2) * mu
                assert gap.min() > 0
                save[f"c_{n}_{i}_{steps}"] = coeff
                save[f"g_{n}_{i}_{steps}"] = gap
            report(n, i)
        del h, ops
    np.savez_compressed(OUT / "time.npz", **save)


def kernel(
    data: dict[str, np.ndarray],
    tau: float | None,
    steps: int = 104,
    sector: int | None = None,
) -> np.ndarray:
    out = np.zeros((24, 24))
    counts = np.zeros(24)
    for i in range(24):
        if counts[i]:
            continue
        col = np.zeros(24)
        for n in [sector] if sector else [12, 16]:
            key = f"{n}_{i}_{steps}"
            gaps = data["g_" + key]
            col += data["c_" + key] @ (1 / gaps if tau is None else np.exp(-tau * gaps))
        for p in group():
            out[p, p[i]] += col
            counts[p[i]] += 1
    out /= counts
    assert np.linalg.norm(out - out.T) < 1e-8
    return (out + out.T) / 2


if __name__ == "__main__":
    build()
    d = dict(np.load(OUT / "time.npz"))
    report(
        "K defect",
        np.linalg.norm(kernel(d, None) - np.load(OUT / "square_full.npz")["K"]),
    )
    for t in (0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2, 4, 8, 16):
        m = kernel(d, t)
        w, v = np.linalg.eigh(m)
        report(t, w[-3:], symmetry(v[:, -1]), np.linalg.norm(m - kernel(d, t, 72)))
