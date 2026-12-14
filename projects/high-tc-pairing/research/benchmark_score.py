# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Cross-check model proxies, pair response and imaginary-time forecasts."""

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
from benchmark_bonds import permutations, symmetry
from benchmark_log import report
from benchmark_square import OUT, bonds
from benchmark_time import kernel
from scipy.optimize import brentq


def read(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8", dtype=None)


def write(name: str, rows: list[dict]) -> None:
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def dome() -> None:
    # LSCO films, Table I, https://arxiv.org/pdf/cond-mat/0305021#page=25
    x = np.array([0.1, 0.12, 0.15, 0.2, 0.25])
    T = np.array([21.1, 23.8, 27.2, 26.3, 14.8])
    atlas = read(OUT.parent / "geometry/atlas.csv")
    phase = read(OUT.parent / "doping/phase.csv")
    phase = np.sort(phase[phase["L"] == 12], order="hole_fraction")

    def mean(n: int, k: str) -> float:
        v = atlas[(atlas["L"] == 12) & (atlas["n"] == n)][k]
        assert len(v) == 11
        return np.mean(np.cos(np.deg2rad(v)) ** 2)

    p = phase["hole_fraction"]
    assert np.all(np.diff(p) > 0) and p[0] <= x.min() and p[-1] >= x.max()
    models = {
        "alignment": [mean(n, "addition_removal_angle") for n in phase["N"]],
        "d_weight": [mean(n, "d_angle") for n in phase["N"]],
        "current": phase["j"],
    }
    write(
        "raw",
        [dict(p=v, **{k: a[i] for k, a in models.items()}) for i, v in enumerate(p)],
    )
    curves = {k: np.interp(x, p, a) for k, a in models.items()}
    curves.update(flat=np.ones_like(x), empirical=1 - 82.6 * (x - 0.16) ** 2)
    curves = {k: y / y.max() for k, y in curves.items()}
    ref = T / T.max()
    write(
        "dome",
        [
            dict(x=v, TCI_K=T[i], film=ref[i], **{k: a[i] for k, a in curves.items()})
            for i, v in enumerate(x)
        ],
    )
    rows = []
    for name, y in curves.items():
        rows.append(
            dict(
                model=name,
                MAE_pp=100 * np.abs(y - ref).mean(),
                peak_x=x[np.argmax(y)] if np.ptp(y) > 0 else "",
                rises_to_015=bool(y[0] < y[2]),
                falls_after_015=bool(y[2] > y[-1]),
                max_error_pp=100 * np.abs(y - ref).max(),
            )
        )
    report(rows)
    write("errors", rows)


def fields(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    d = np.array([1 if j - i == 1 else -1 for i, j in bonds(4)]) / np.sqrt(24)
    return dict(
        uniform_d=d,
        uniform_s=np.ones(24) / np.sqrt(24),
        low=b["low"],
        gram=a["equal_time"],
        connected=a["cumulant"],
    )


def predict(
    C: Callable[[float], np.ndarray], v: np.ndarray, depth: int, m: int, last: int = 5
) -> dict[str, float]:
    # v fixes a single real source. State samples at k/8, 0 <= k < depth.
    assert m > last >= 2 * depth - 1
    offset = last - (2 * depth - 1)
    moments = np.array([v @ C(i / 8) @ v for i in range(2 * m + 1)])
    ix = np.add.outer(np.arange(depth), np.arange(depth))
    norm = moments[2 * m]
    # Shift start of the Krylov orbit so all models use moments through last/8.
    train = moments[ix + offset]
    prop = np.linalg.solve(train, moments[ix + offset + 1])
    forecast = train[0] @ np.linalg.matrix_power(prop, m - offset)[:, 0]
    # Evolve starting from the first vector of the shifted basis at offset/16.
    assert offset % 2 == 0
    target = moments[m + offset // 2 + np.arange(depth)]
    coeff = np.linalg.matrix_power(prop, m - offset // 2)[:, 0]
    return dict(
        last_input=last / 8,
        outside=1 - target @ np.linalg.solve(train, target) / norm,
        state_error_sq=(norm - 2 * target @ coeff + coeff @ train @ coeff) / norm,
        relative_C_error=abs(forecast / moments[m] - 1),
        condition=np.linalg.cond(train),
    )


def score() -> None:
    a = dict(np.load(OUT / "square.npz"))
    b = dict(np.load(OUT / "square_full.npz"))
    data = dict(np.load(OUT / "time.npz"))

    def C(t: float) -> np.ndarray:
        return kernel(data, t)

    K = b["K"]
    principal = b["vectors"][:, -1]
    V = fields(a, b)
    V.update(both=np.linalg.eigh(C(0))[1][:, -1], optimal=principal)
    rows = []
    for k, v in V.items():
        rows.append(
            dict(
                source=k,
                **symmetry(v),
                overlap2=(v @ principal) ** 2,
                K=v @ K @ v,
                retained=v @ K @ v / b["eigenvalues"][-1],
            )
        )
    write("channels", rows)
    rot, mirror = permutations(4)
    R = np.eye(24)[rot]
    M = np.eye(24)[mirror]

    def subspace(sign: int) -> np.ndarray:
        P = (
            (np.eye(24) + M)
            @ sum(np.linalg.matrix_power(sign * R, j) for j in range(4))
            / 8
        )
        z, y = np.linalg.eigh(P)
        return y[:, z > 0.5]

    A, B = subspace(1), subspace(-1)

    def levels(t: float) -> list[float]:
        return [np.linalg.eigvalsh(Q.T @ C(t) @ Q)[-1] for Q in (A, B)]

    root = brentq(lambda t: np.subtract(*levels(t)), 0, 0.1)
    summary = []
    for t in sorted([*np.linspace(0, 0.1, 101), root, 0.25, 0.5, 1, 2, 4]):
        s, d = levels(t)
        y = np.linalg.eigvalsh(C(t))
        summary.append(
            dict(
                tau=t,
                A1=s,
                B1=d,
                first=y[-1],
                second=y[-2],
                third=y[-3],
                drift=np.linalg.norm(C(t) - kernel(data, t, 72)),
            )
        )
    report("crossing", root, "max drift", max(x["drift"] for x in summary))
    write("time", summary)
    forecasts(C, V)


def forecasts(C: Callable[[float], np.ndarray], V: dict[str, np.ndarray]) -> None:
    rows = []
    for name in ("low", "uniform_d", "uniform_s", "gram"):
        for depth in (1, 2, 3):
            for m in (8, 16, 32):
                row = dict(
                    source=name, depth=depth, tau=m / 8, **predict(C, V[name], depth, m)
                )
                if name == "low":
                    report(row)
                rows.append(row)
    write("forecast", rows)
    v = V["low"]
    tests = []
    for tau in (0.5, 1.0, 2.0, 4.0):
        for times in ([0], [0, 0.125], [0, 0.125, 0.25]):
            W = np.block([[C(i + j) for j in times] for i in times])
            y = np.hstack([C(tau + i) @ v for i in times])
            norm = v @ C(2 * tau) @ v
            U = np.kron(np.eye(len(times)), v)
            tests.append(
                dict(
                    tau=tau,
                    layers=len(times),
                    outside_all=1 - y @ np.linalg.solve(W, y) / norm,
                    outside_low=1
                    - y @ U.T @ np.linalg.solve(U @ W @ U.T, U @ y) / norm,
                )
            )
    write("projection", tests)


if __name__ == "__main__":
    dome()
    score()
