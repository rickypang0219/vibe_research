# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Mirror-resolved pair spectral measures on a 2 x 6 open Hubbard ladder."""

import csv
from pathlib import Path

import numpy as np
from pair_ladder import D, annihilators, hopping, pair_states
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import LinearOperator, eigsh

OUT = Path(__file__).with_name("geometry")


def sector(L, n, u, site):
    ops = annihilators(2 * L, n)
    h = hopping(L, 1.0) + np.diag(site)
    t = sum(h[i, j] * (ops[i].T @ ops[j]) for i, j in zip(*h.nonzero()))
    occ = np.stack([op.getnnz(axis=0) for op in ops]).astype(float)
    cost = u * (occ.T @ occ)

    def apply(v):
        p = v.reshape(cost.shape)
        return (t @ p + (t @ p.T).T + cost * p).ravel()

    H = LinearOperator((cost.size, cost.size), matvec=apply, dtype=float)
    e, w = eigsh(
        H,
        k=1,
        which="SA",
        tol=1e-11,
        v0=np.random.default_rng(455 + n).normal(size=cost.size),
    )
    err = np.linalg.norm(apply(w[:, 0]) - e[0] * w[:, 0])
    assert err < 1.0e-8
    print(n, cost.size, e[0], err, flush=True)
    return H, ops, e[0], w[:, 0]


def lanczos(H, b, steps=144):
    # Tridiagonal quadrature for <b|(H-z)^-1|b>. Duplicate Ritz nodes may occur.
    norm = np.linalg.norm(b)
    a = []
    betas = []
    v = b / norm
    prev = 0.0
    for k in range(steps):
        z = H @ v - prev
        al = v @ z
        z -= al * v
        a.append(al)
        beta = np.linalg.norm(z)
        if beta < 1e-13 or k == steps - 1:
            break
        betas.append(beta)
        prev = beta * v
        v = z / beta

    def rule(n):
        e, q = eigh_tridiagonal(a[:n], betas[: min(n, len(a)) - 1])
        return e, norm**2 * q[0] ** 2

    return rule


def spectrum(L=6, n=5, u=8.0, site=None, steps=144):
    if site is None:
        site = np.repeat(
            [0.15 * 0.14927 / 2] * 2 + [0.15] * 2 + [0.15 * 0.14927 / 2] * 2, 2
        )
    _, ops, e0, psi = sector(L, n, u, site)
    minus = sector(L, n - 1, u, site)
    plus = sector(L, n + 1, u, site)
    mu = (plus[2] - minus[2]) / 4
    rows = []
    summary = []
    for s, (H, ms, eg, g) in [(-1, minus), (1, plus)]:
        maps = ops if s < 0 else [a.T for a in ms]
        state = psi.reshape(ops[0].shape[1], -1)
        dim = 2 * L
        a, b = [
            D @ pair_states(maps, state, sites)
            for sites in ([0, 1, 2, 3], [dim - 2, dim - 1, dim - 4, dim - 3])
        ]
        ref = e0 + 2 * s * mu
        for parity in (1, -1):
            w = (a + parity * b) / np.sqrt(2)
            rule = lanczos(H, w, steps)
            val = []
            for count in [48, 96, steps]:
                e, weights = rule(count)
                omega = e - ref
                assert omega.min() > 0
                np.testing.assert_allclose(weights.sum(), w @ w, atol=1e-10)
                np.testing.assert_allclose(
                    weights @ omega, w @ (H @ w - ref * w), atol=1e-9
                )
                val.append(weights @ (1 / omega))
            exact_0 = (w @ g) ** 2 / (eg - ref)
            low = (weights / omega)[abs(e - eg) < 1e-6].sum()
            np.testing.assert_allclose(exact_0, low, atol=1e-7)
            rec = dict(
                sector=s,
                parity=parity,
                mu=mu,
                cost=eg - ref,
                first_visible=min(omega[weights > 1.0e-8]),
                ground=exact_0,
                chi48=val[0],
                chi96=val[1],
                chi=val[2],
                change=abs(val[2] - val[1]),
            )
            summary.append(rec)
            print(rec, flush=True)
            for en, v in zip(omega, weights):
                rows.append(
                    dict(
                        sector=s,
                        parity=parity,
                        cost=en,
                        weight=v,
                        chi=v / en,
                        cross=parity * v / (2 * en),
                    )
                )
    return rows, summary


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, data in zip(["quadrature", "spectrum"], spectrum()):
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
