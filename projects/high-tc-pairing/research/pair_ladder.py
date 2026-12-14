# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "matplotlib==3.11.2"]
# ///
"""Ground-state singlet correlations on open two-leg Hubbard ladders.

uv run --script research/pair_ladder.py
Sites 2*x+y. Spin-up orbitals precede spin-down. Nearest-neighbour hoppings
are one except for the two bonds across the middle cut (bridge). Optional diagonal hopping tp.
"""

import csv
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

OUT = Path(__file__).with_name("ladder")
PAIRS = list(combinations_with_replacement(range(4), 2))
# Local labels 0,1 = outside rung, 2,3 = inside rung at each end.
D = np.array(
    [{(0, 2): 0.5, (1, 3): 0.5, (0, 1): -0.5, (2, 3): -0.5}.get(p, 0.0) for p in PAIRS]
)


def basis(sites, n):
    return [sum(1 << i for i in occupied) for occupied in combinations(range(sites), n)]


def annihilators(sites, n):
    src = basis(sites, n)
    dst = {s: i for i, s in enumerate(basis(sites, n - 1))}
    ops = []
    for j in range(sites):
        bit = 1 << j
        col = [k for k, s in enumerate(src) if s & bit]
        row = [dst[src[k] ^ bit] for k in col]
        val = [(-1.0) ** ((src[k] & (bit - 1)).bit_count()) for k in col]
        ops.append(csr_matrix((val, (row, col)), shape=(len(dst), len(src))))
    return ops


def hopping(length, bridge, tp=0.0):
    h = np.zeros((2 * length, 2 * length))
    for x in range(length):
        h[2 * x, 2 * x + 1] = -1.0
        if x + 1 < length:
            for y in (0, 1):
                i = 2 * x + y
                h[i, i + 2] = -bridge if 2 * (x + 1) == length else -1.0
                h[i, 2 * x + 3 - y] = -tp
    return h + h.T


def ground(length, n, u, bridge, seed=734, tp=0.0):
    """Equal spin populations n. Factorized H avoids constructing the many-body matrix."""
    a = annihilators(2 * length, n)
    h = hopping(length, bridge, tp)
    t = sum(h[i, j] * (a[i].T @ a[j]) for i, j in zip(*h.nonzero()))
    occ = np.stack([op.getnnz(axis=0) for op in a]).astype(float)
    cost = u * (occ.T @ occ)
    size = cost.size

    def apply(v):
        p = v.reshape(cost.shape)
        return (t @ p + (t @ p.T).T + cost * p).ravel()

    op = LinearOperator((size, size), matvec=apply, dtype=float)
    e, vec = eigsh(
        op,
        which="SA",
        k=2,
        tol=1e-10,
        ncv=24,
        v0=np.random.default_rng(seed).normal(size=size),
    )
    residual = np.linalg.norm(apply(vec[:, 0]) - e[0] * vec[:, 0])
    assert residual < 1e-8 and e[1] - e[0] > 1e-8, (residual, e)
    return (
        vec[:, 0].reshape(cost.shape),
        a,
        dict(energy=e[0], gap_sz0=e[1] - e[0], residual=residual, dimension=size),
    )


def pair_states(a, psi, block):
    """Rows are P_ij |psi>. Common (-1)^(n_up-1) cancels in all overlaps."""
    rows = []
    for i, j in PAIRS:
        x, y = block[i], block[j]
        v = a[x] @ psi @ a[y].T
        if x != y:
            v = (v + a[y] @ psi @ a[x].T) / np.sqrt(2)
        rows.append(v.ravel())
    return np.stack(rows)


def wick(g):
    """Normal contractions in a number-conserving, spin-symmetric state."""
    return np.array(
        [
            [
                (g[i, k] * g[j, l] + g[i, l] * g[j, k])
                / np.sqrt((1 + (i == j)) * (1 + (k == l)))
                for k, l in PAIRS
            ]
            for i, j in PAIRS
        ]
    )


def diagnostics(m):
    u, s, vt = np.linalg.svd(m)
    # Resolve the top mode only when unique. Fix sign for exporting vectors.
    if s[0] < 1e-11 or s[0] - s[1] < 1e-10:
        left = right = np.full(10, np.nan)
    else:
        sign = -1 if D @ u[:, 0] < 0 else 1
        left, right = sign * u[:, 0], sign * vt[0]
    return dict(
        sigma1=s[0],
        sigma2=s[1],
        norm=np.linalg.norm(s),
        rank1_share=(s[0] / np.linalg.norm(s)) ** 2 if s[0] > 1e-11 else np.nan,
        d_left_sq=(D @ left) ** 2,
        d_right_sq=(D @ right) ** 2,
        d_signed=D @ m @ D,
        **{
            f"{side}{i}{j}": z
            for side, vec in [("L", left), ("R", right)]
            for (i, j), z in zip(PAIRS, vec)
        },
    )


def measure(length, holes, u, bridge=1.0, tp=0.0):
    n = length - holes // 2
    psi, a, meta = ground(length, n, u, bridge, tp=tp)
    assert np.linalg.norm(psi - psi.T) < 1e-7
    left = [0, 1, 2, 3]
    lvec = pair_states(a, psi, left)
    singles = np.stack([(op @ psi).ravel() for op in a])
    rho = singles @ singles.T
    assert abs(np.trace(rho) - n) < 1e-9
    if not u:
        levels, orbitals = np.linalg.eigh(hopping(length, bridge, tp))
        assert levels[n] - levels[n - 1] > 1e-8
        assert abs(2 * sum(levels[:n]) - meta["energy"]) < 1e-9
        assert np.linalg.norm(rho - orbitals[:, :n] @ orbitals[:, :n].T) < 1e-8
    for r in range(2, length - 1):
        right = [2 * r + 2, 2 * r + 3, 2 * r, 2 * r + 1]
        rvec = pair_states(a, psi, right)
        g = rho[np.ix_(left, right)]
        raw = lvec @ rvec.T
        normal = wick(g)
        excess = raw - normal
        if not u:
            assert np.linalg.norm(excess) < 1e-9
        if r == length - 2:
            assert np.linalg.norm(raw - raw.T) < 1e-8
        info = dict(
            length=length,
            holes=holes,
            U=u,
            bridge=bridge,
            tp=tp,
            buffer=r - 2,
            **meta,
            single_norm=np.linalg.norm(g),
        )
        yield (
            info,
            dict(
                raw=raw,
                wick=normal,
                cumulant=excess,
                gramL=lvec @ lvec.T,
                gramR=rvec @ rvec.T,
                single=g,
            ),
        )


def cases():
    for u in (0, 2, 4, 6, 8, 12):
        yield 6, 2, u, 1.0, -0.2
    for length in (4, 6):
        for u in (0, 2, 4, 6, 8, 12):
            yield length, 2, u, 1.0
    for bridge in (0.1, 0.25, 0.5, 0.75):
        for u in (0, 2, 4, 6, 8, 12):
            yield 4, 2, u, bridge
    for length in (4, 6):
        for u in (0, 4, 8):
            yield length, 0, u, 1.0


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rows, matrices = [], {}
    for case in cases():
        print(case, flush=True)
        for info, blocks in measure(*case):
            key = f"m{len(matrices):03d}"
            for name, m in blocks.items():
                matrices[key + "_" + name] = m
            for name in ("raw", "wick", "cumulant"):
                rows.append(
                    dict(key=key, **info, channel=name, **diagnostics(blocks[name]))
                )
    write_csv("spectra.csv", rows)
    np.savez_compressed(OUT / "matrices.npz", **matrices)


if __name__ == "__main__":
    main()
