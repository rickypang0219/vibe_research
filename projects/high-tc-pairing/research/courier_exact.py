# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Full N+2 and N-2 resolvents on a small ladder, and independent finite-field checks."""

import numpy as np
import scipy.sparse as sp
from pair_ladder import PAIRS, D, annihilators, basis, hopping, pair_states
from scipy.sparse.linalg import cg, eigsh


def quadratic(h, n, left, right):
    """Cross response, ordered up/down pairs. n is the number of occupied spatial orbitals."""
    energies, q = np.linalg.eigh(h)
    assert energies[n] - energies[n - 1] > 1.0e-8
    energies -= energies[n - 1 : n + 1].mean()

    def orbital_pairs(block, s):
        u = q[block, s]
        return np.stack(
            [
                (
                    (np.outer(u[i], u[j]) + np.outer(u[j], u[i]))
                    / np.sqrt(2 * (1 + (i == j)))
                ).ravel()
                for i, j in PAIRS
            ]
        )

    out = {}
    for name, s in [("remove", slice(0, n)), ("add", slice(n, None))]:
        a = orbital_pairs(left, s)
        b = orbital_pairs(right, s)
        cost = np.abs(energies[s, None] + energies[None, s]).ravel()
        out[name] = (a / cost) @ b.T
        if name == "remove":
            out["M"] = a @ b.T
    out["K"] = out["remove"] + out["add"]
    return out


def free_field(h, n, left, right, eta):
    """Ten independent one-sided sources in a particle-up / hole-down basis."""
    m = len(h)
    h = h - np.eye(m) * np.linalg.eigvalsh(h)[n - 1 : n + 1].mean()

    def forms(block):
        a = np.zeros((10, m, m))
        for k, (i, j) in enumerate(PAIRS):
            x, y = block[i], block[j]
            a[k, x, y] = a[k, y, x] = 1.0 if x == y else 1 / np.sqrt(2)
        return a

    obs = forms(right)
    responses = []
    for src in forms(left):
        e, u = np.linalg.eigh(np.block([[h, -eta * src], [-eta * src, -h.T]]))
        assert e[m - 1] < 0 < e[m]
        block = u[:m, :m] @ u[m:, :m].T
        responses.append(np.einsum("ijk,jk->i", obs, block) / eta)
    return np.stack(responses, axis=1)


def sector(n, u):
    h = hopping(4, 1.0)
    states = basis(8, n)
    if n == 0:
        return sp.csr_matrix((1, 1)), []
    ops = annihilators(8, n)
    t = sum(h[i, j] * (ops[i].T @ ops[j]) for i, j in zip(*h.nonzero()))
    v = u * np.array([[(x & y).bit_count() for y in states] for x in states])
    return (sp.kronsum(t, t) + sp.diags(v.ravel())).tocsr(), ops


def lowest(h, seed=482):
    rng = np.random.default_rng(seed)
    e, w = eigsh(h, k=1, which="SA", v0=rng.normal(size=h.shape[0]), tol=1.0e-12)
    return e[0], w[:, 0]


LEFT = [0, 1, 2, 3]
RIGHT = [6, 7, 4, 5]


def resolvent(u):
    h, ops = sector(3, u)
    e0, y = lowest(h)
    minus, _ = sector(2, u)
    plus, extra = sector(4, u)
    mu = (lowest(plus)[0] - lowest(minus)[0]) / 4
    out = {"mu": mu, "E": e0}
    for name, H, sign, mats in [
        ("remove", minus, -1, ops),
        ("add", plus, 1, [a.T for a in extra]),
    ]:
        lhs = H - sp.eye(H.shape[0]) * (e0 + 2 * sign * mu)
        assert lowest(lhs)[0] > 1.0e-6
        a, b = [pair_states(mats, y.reshape(56, 56), block) for block in (LEFT, RIGHT)]
        rows = []
        for v in a:
            sol, status = cg(lhs, v, rtol=1e-11, atol=1e-13)
            assert status == 0 and np.linalg.norm(lhs @ sol - v) < 1e-9
            rows.append(b @ sol)
        out[name] = np.stack(rows)
        if name == "remove":
            out["M"] = a @ b.T
        else:
            np.testing.assert_allclose(a @ b.T, out["M"], atol=1.0e-10)
    out["K"] = out["add"] + out["remove"]
    return out


def finite_field(u, mu, vec, eta=0.002):
    """Solve across all nine Sz=0 sectors without the resolvent expansion."""
    sectors = [sector(n, u) for n in range(9)]
    h = sp.block_diag(
        [m - 2 * n * mu * sp.eye(m.shape[0]) for n, (m, _) in enumerate(sectors)],
        format="csr",
    )
    sources = []
    for n, (_, ops) in enumerate(sectors[1:], 1):

        def operator(block, n=n, ops=ops):
            return (-1) ** (n - 1) * sum(
                w
                * (
                    sp.kron(ops[block[i]], ops[block[j]])
                    + sp.kron(ops[block[j]], ops[block[i]])
                )
                / np.sqrt(2 * (1 + (i == j)))
                for (i, j), w in zip(PAIRS, vec)
                if w
            )

        sources.append((operator(LEFT), operator(RIGHT)))
    fields = []
    for sign in (1, -1):
        q = sp.block_diag([l + sign * r for l, r in sources], format="coo")
        off = sp.csr_matrix((q.data, (q.row, q.col + 1)), shape=h.shape)
        fields.append(lowest(h - eta * (off + off.T))[0])
    return (fields[1] - fields[0]) / (4 * eta**2)


if __name__ == "__main__":
    for interaction in (0.0, 8.0):
        result = resolvent(interaction)
        print(
            interaction,
            result["mu"],
            D @ result["K"] @ D,
            finite_field(interaction, result["mu"], D),
        )
