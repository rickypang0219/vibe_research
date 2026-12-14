# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Susceptibility of competing square-cluster bond fields, projected t-J, N=14."""

import csv

import numpy as np
from benchmark_bonds import removal, symmetry
from benchmark_log import report
from benchmark_square import CACHE, OUT, Basis, bonds
from geometry_spectrum import lanczos


def main() -> None:
    def get(n: int) -> tuple[float, np.ndarray]:
        with np.load(CACHE / f"N{n}_J0.3.npz") as z:
            return z["energy"][0], z["state"]

    em, m = get(12)
    e, g = get(14)
    ep, p = get(16)
    mu = (ep - em) / 4
    cost = (em + ep) / 2 - e
    assert cost > 0
    with np.load(OUT / "square.npz") as z:
        a, b = z["N16_to_14"], z["N14_to_12"]
        shape = np.linalg.svd(np.column_stack([a, b]), full_matrices=False)[0][:, 0]
        fields = dict(
            uniform_d=np.array([1 if j - i == 1 else -1 for i, j in bonds(4)])
            / np.sqrt(24),
            uniform_s=np.ones(24) / np.sqrt(24),
            low=shape,
            gram=z["equal_time"],
            connected=z["cumulant"],
        )
        gram = z["Gram"]
    minus = removal(Basis(4, 14), g)
    plus = removal(Basis(4, 16), g, adjoint=True)
    np.testing.assert_allclose(minus @ m, b, atol=1.0e-10)
    np.testing.assert_allclose(plus @ p, a, atol=1.0e-10)
    data = {
        key: dict(
            field=key,
            rotation=symmetry(x)["rotation"],
            equal_time=x @ gram @ x,
            lowest=((x @ a) ** 2 + (x @ b) ** 2) / cost,
        )
        for key, x in fields.items()
    }
    inputs = [(16, plus, e + 2 * mu, "plus"), (12, minus, e - 2 * mu, "minus")]
    for n, op, ref, label in inputs:
        h = Basis(4, n).matrix(0.3)
        for name, x in fields.items():
            y = x @ op
            rule = lanczos(h, y, 90)
            values = []
            for steps in [55, 90]:
                omegas, w = rule(steps)
                assert min(omegas - ref) > 0
                values.append(w @ (1 / (omegas - ref)))
            data[name][label] = values[-1]
            data[name][label + "_drift"] = abs(values[-1] - values[0])
            report(n, name, values)
    rows = list(data.values())
    for row in rows:
        row["total"] = row["minus"] + row["plus"]
        row["fraction"] = row["lowest"] / row["total"]
    with (OUT / "square_response.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
