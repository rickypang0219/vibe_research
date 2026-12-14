# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1","matplotlib==3.11.2"]
# ///
"""Transition amplitudes between independently optimized ground states at N and N+2."""

import numpy as np
from doping_run import OUT, state_file
from ladder_correlations import DN, ID, UP, string
from pair_ladder import PAIRS
from scipy.sparse import csr_matrix


def state(L, n):
    with np.load(state_file(L, n, 384)) as z:
        return [[csr_matrix(m) for m in z[f"B{i}"]] for i in range(2 * L)]


def step(env, bra, ket, op):
    return sum(op[p, q] * (bra[p] @ env @ ket[q].T) for p, q in zip(*op.nonzero()))


def backward(mats):
    return [[m.T.tocsr() for m in row] for row in mats]


def amplitudes(low, high):
    """Compute <N|P_ij|N+2> with explicit parity strings, in physical site order."""
    size = len(low)
    assert size == len(high)
    left = [csr_matrix([[1.0]])]
    right = [None] * size + [csr_matrix([[1.0]])]
    a, b = backward(low), backward(high)
    for k in range(size):
        left.append(step(left[-1], a[k], b[k], ID))
    for k in reversed(range(size)):
        right[k] = step(right[k + 1], low[k], high[k], ID)
    assert abs(left[-1][0, 0]) < 1.0e-10

    def local(start):
        def part(i, j):
            seq = string([(DN, j), (UP, i)])
            lo, hi = min(i, j), max(i, j)
            m = left[start + lo]
            for k in range(lo, hi + 1):
                m = step(m, a[start + k], b[start + k], seq[k])
            return m.multiply(right[start + hi + 1]).sum()

        return [
            part(i, j) if i == j else (part(i, j) + part(j, i)) / np.sqrt(2)
            for i, j in PAIRS
        ]

    return np.array([local(k) for k in range(0, size - 2, 2)])


def compute(L, n):
    a = amplitudes(state(L, n), state(L, n + 2))
    assert np.linalg.norm(a) > 1.0e-8
    np.save(OUT / f"L{L}_N{n}_to_{n + 2}.npy", a)
    print(L, n, np.round(np.linalg.norm(a, axis=1), 4), flush=True)


if __name__ == "__main__":
    for L, lo in [(12, [16, 18, 20, 22]), (18, [28, 30])]:
        for n in lo:
            compute(L, n)
