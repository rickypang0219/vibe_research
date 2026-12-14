# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Open square projected t-J cluster. Fock order by site, up before down."""

import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from benchmark_log import report
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

OUT = Path(__file__).with_name("benchmarks")
CACHE = OUT.parents[1] / "tmp" / "square_states"


def masks(L: int, n: int) -> list[int]:
    return [sum(1 << i for i in sites) for sites in combinations(range(L), n)]


@lru_cache(None)
def bonds(L: int) -> list[tuple[int, int]]:
    return [
        (i, i + s)
        for i in range(L**2)
        for s in (1, L)
        if (s == 1 and i % L < L - 1) or (s == L and i + s < L**2)
    ]


class Basis:
    def __init__(self, L: int, n: int) -> None:
        self.L, self.n = L, n
        self.occ = masks(L**2, n)
        self.index = {o: i for i, o in enumerate(self.occ)}
        self.up = np.array(masks(n, (n + 1) // 2), dtype=np.int32)
        self.ns = len(self.up)
        self.size = len(self.occ) * self.ns
        self.look = np.full(1 << n, -1, dtype=np.int32)
        self.look[self.up] = np.arange(self.ns)

    def hop(self, i: int, j: int) -> np.ndarray:
        a = self.up
        if i == j:
            return np.arange(self.ns, dtype=np.int32)
        removed = (a & ((1 << i) - 1)) | ((a >> (i + 1)) << i)
        moved = (
            (removed & ((1 << j) - 1))
            | ((removed >> j) << (j + 1))
            | (((a >> i) & 1) << j)
        )
        return self.look[moved]

    def flip(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        ids = np.flatnonzero(((self.up >> i) ^ (self.up >> j)) & 1)
        return ids, self.look[self.up[ids] ^ (1 << i) ^ (1 << j)]

    def matrix(self, J: float) -> csr_matrix:
        hop = lru_cache(None)(self.hop)
        flip = lru_cache(None)(self.flip)
        ns = self.ns
        links = bonds(self.L)
        # Each bond contributes at most one off-diagonal entry per state.
        count = self.size * (1 + len(links))
        columns = np.empty(count, dtype=np.int32)
        vals = np.empty(count)
        ptr = np.zeros(self.size + 1, dtype=np.int32)
        base = 0
        for k, occ in enumerate(self.occ):
            x = np.empty((ns, len(links) + 1), dtype=np.int32)
            v = np.zeros_like(x, dtype=float)
            row = np.arange(ns)
            x[:, 0] = k * ns + row
            pos = np.ones(ns, dtype=np.int32)
            for i, j in links:
                a, b = occ >> i & 1, occ >> j & 1
                if not (a or b):
                    continue
                left = (occ & ((1 << i) - 1)).bit_count()
                h = (occ & ((1 << j) - 1)).bit_count()
                if a and b:
                    ids, flipped = flip(left, h)
                    v[ids, 0] -= J / 2
                    v[ids, pos[ids]] = J / 2
                    x[ids, pos[ids]] = k * ns + flipped
                    pos[ids] += 1
                else:
                    # Insert the moved spin in the destination's sorted list.
                    h -= a
                    to = self.index[occ ^ (1 << i) ^ (1 << j)]
                    x[row, pos] = to * ns + (hop(left, h) if a else hop(h, left))
                    v[row, pos] = -((-1) ** (h - left))
                    pos += 1
            mask = np.arange(len(links) + 1) < pos[:, None]
            end = base + int(pos.sum())
            columns[base:end] = x[mask]
            vals[base:end] = v[mask]
            ptr[k * ns + 1 : (k + 1) * ns + 1] = base + np.cumsum(pos)
            base = end
        assert columns[:base].min() >= 0 and columns[:base].max() < self.size
        return csr_matrix(
            (vals[:base], columns[:base], ptr), shape=(self.size, self.size)
        )


def solve(L: int, n: int, J: float) -> tuple[Basis, np.ndarray, np.ndarray, float]:
    basis = Basis(L, n)
    h = basis.matrix(J)
    rng = np.random.default_rng(734)
    x, y = rng.standard_normal((2, h.shape[0]))
    assert np.isclose(x @ (h @ y), y @ (h @ x), atol=1e-9)
    report("sector", n, h.shape, h.nnz)
    e, w = eigsh(h, k=2, which="SA", v0=x, tol=1e-10, ncv=20)
    err = np.linalg.norm(h @ w[:, 0] - e[0] * w[:, 0])
    assert err < 1.0e-7
    return basis, e, w[:, 0], err


def cache(n: int, J: float = 0.3) -> None:
    path = CACHE / f"N{n}_J{J}.npz"
    if path.exists():
        return
    CACHE.mkdir(exist_ok=True, parents=True)
    basis, e, state, err = solve(4, n, J)
    np.savez(path, energy=e, state=state, residual=err)
    report(n, e, err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="+", type=int)
    parser.add_argument("--J", type=float, default=0.3)
    args = parser.parse_args()
    for n in args.n:
        cache(n, args.J)
