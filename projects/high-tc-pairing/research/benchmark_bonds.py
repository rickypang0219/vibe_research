# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Square-cluster singlet transitions and equal-time correlation diagnostics."""

import csv
from collections.abc import Callable

import numpy as np
from benchmark_log import report
from benchmark_parent import ang
from benchmark_square import CACHE, OUT, Basis, bonds


def drop(word: np.ndarray, i: int) -> np.ndarray:
    return (word & ((1 << i) - 1)) | ((word >> (i + 1)) << i)


def removal(
    b: Basis, psi: np.ndarray, pair: bool = True, adjoint: bool = False
) -> np.ndarray:
    assert b.n % 2 == 0
    out = Basis(b.L, b.n - (2 if pair else 1))
    ops = bonds(b.L) if pair else [(i, None) for i in range(b.L**2)]
    data = np.zeros((len(ops), b.size if adjoint else out.size))
    blocks = psi.reshape(-1, out.ns if adjoint else b.ns)
    u = b.up
    for i, (left, r) in enumerate(ops):
        maps = {}
        for k, occ in enumerate(b.occ):
            if not (occ >> left & 1) or (pair and not (occ >> r & 1)):
                continue
            a = (occ & ((1 << left) - 1)).bit_count()
            h = (occ & ((1 << r) - 1)).bit_count() if pair else 0
            idx = (a, h)
            if idx not in maps:
                if pair:
                    valid = np.flatnonzero(((u >> a) ^ (u >> h)) & 1)
                    reduced = drop(drop(u[valid], h), a)
                    sign = (
                        (-1) ** (a + h - 1)
                        * (2 * ((u[valid] >> a) & 1) - 1)
                        / np.sqrt(2)
                    )
                else:
                    valid = np.flatnonzero(((u >> a) & 1) == 0)
                    reduced = drop(u[valid], a)
                    sign = (-1) ** a
                maps[idx] = valid, out.look[reduced], sign
            valid, to, sign = maps[idx]
            new = occ ^ (1 << left) ^ ((1 << r) if pair else 0)
            # Both singlet orientations contribute to the same destination.
            if adjoint:
                data[i, k * b.ns + valid] = blocks[out.index[new], to] * sign
            else:
                np.add.at(
                    data[i], out.index[new] * out.ns + to, blocks[k, valid] * sign
                )
    return data


def permutations(L: int) -> tuple[list[int], list[int]]:
    links = bonds(L)

    def transform(f: Callable[[int, int], int]) -> list[int]:
        out = []
        for i, j in links:
            a, b = [f(*divmod(k, L)) for k in (i, j)]
            out.append(links.index(tuple(sorted([a, b]))))
        return out

    return transform(lambda x, y: y * L + L - 1 - x), transform(
        lambda x, y: x * L + L - 1 - y
    )


def symmetry(v: np.ndarray, L: int = 4) -> dict[str, float]:
    rot, reflect = permutations(L)
    v = v / np.linalg.norm(v)
    d = np.array([1 if j - i == 1 else -1 for i, j in bonds(L)])
    return dict(
        rotation=float(v @ v[rot]),
        axial=float(v @ v[reflect]),
        d_overlap=float((v @ d) ** 2 / (d @ d)),
        sign_error=float(np.linalg.norm(v + v[rot]) / 2),
    )


def baseline(G: np.ndarray, L: int) -> np.ndarray:
    return np.array(
        [
            [G[i, k] * G[j, left] + G[i, left] * G[j, k] for k, left in bonds(L)]
            for i, j in bonds(L)
        ]
    )


def evaluate(J: float) -> None:
    meta = []

    def state(n: int) -> np.ndarray:
        with np.load(CACHE / f"N{n}_J{J}.npz") as z:
            e = z["energy"]
            meta.append(
                dict(N=n, energy=e[0], gap=e[1] - e[0], residual=z["residual"].item())
            )
            return z["state"]

    v12, v14, v15, v16 = map(state, [12, 14, 15, 16])
    add = removal(Basis(4, 16), v16) @ v14
    b = Basis(4, 14)
    single = removal(b, v14, False)
    rho = single @ single.T
    del single
    assert abs(np.trace(rho) - 7) < 1.0e-8
    states = removal(b, v14)
    minus = states @ v12
    gram = states @ states.T
    del states
    kinetic = -4 * sum(rho[i, j] for i, j in bonds(4))
    np.testing.assert_allclose(
        kinetic - J * gram.trace(), meta[1]["energy"], atol=1e-9, rtol=0
    )
    for perm in permutations(4):
        np.testing.assert_allclose(gram, gram[np.ix_(perm, perm)], atol=1e-9, rtol=0)
    cumulant = gram - baseline(rho, 4)
    fields = {"N16_to_14": add, "N14_to_12": minus}
    metrics = []
    for name, m in [("equal_time", gram), ("cumulant", cumulant)]:
        e, v = np.linalg.eigh(m)
        fields[name] = v[:, -1]
        metrics.append(
            dict(
                matrix=name, first=e[-1], second=e[-2], gap=e[-1] - e[-2], trace=e.sum()
            )
        )
    data = [
        dict(name=k, norm=np.linalg.norm(w), **symmetry(w)) for k, w in fields.items()
    ]

    def save(name: str, rows: list[dict]) -> None:
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=rows[0])
            out.writeheader()
            out.writerows(rows)

    save("square_symmetry", data)
    save("square_energies", meta)
    save("square_spectrum", metrics)
    np.savez_compressed(
        OUT / "square.npz",
        Gram=gram,
        connected_matrix=cumulant,
        rho=rho,
        bonds=bonds(4),
        **fields,
    )
    report(
        "Angle",
        ang(add, minus),
        "binding",
        2 * meta[2]["energy"] - meta[1]["energy"] - meta[3]["energy"],
    )
    report(data, metrics)


if __name__ == "__main__":
    evaluate(0.3)
