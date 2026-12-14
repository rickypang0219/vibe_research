# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "matplotlib==3.11.2"]
# ///
"""Contract Jordan-Wigner strings explicitly on the saved real right-canonical MPS."""

import csv
from pathlib import Path

import numpy as np
from ladder_analysis import leading, read
from pair_ladder import PAIRS, D
from scipy.sparse import csr_matrix

OUT = Path(__file__).with_name("long_ladder")
CACHE = OUT.parents[1] / "tmp" / "ladder_mps"
ID = np.eye(4)
PAR = np.diag([1.0, -1.0, -1.0, 1.0])
SZ = np.diag([0.0, 0.5, -0.5, 0.0])
UP = np.zeros((4, 4))
DN = np.zeros((4, 4))
UP[0, 1] = UP[2, 3] = DN[0, 2] = 1.0
DN[1, 3] = -1.0


def string(terms, odd_left=False):
    """Product in written order. Left odd strings must absorb parity from the right."""
    out = [ID] * 4
    for op, site in terms:
        for j in range(site):
            out[j] = out[j] @ PAR
        out[site] = out[site] @ op
    if odd_left:
        out = [op @ PAR for op in out]
    return out


def step(env, matrices, op):
    return sum(
        op[p, q] * (matrices[p] @ env @ matrices[q].T) for p, q in zip(*op.nonzero())
    )


def block(tensors, schmidt, start, left):
    sites = [0, 1, 2, 3] if left else [2, 3, 0, 1]
    indices = list(range(4)) if left else [3, 2, 1, 0]
    order = [[a.T.tocsr() if left else a for a in tensors[start + j]] for j in range(4)]
    initial = csr_matrix(
        np.diag(schmidt[start] ** 2) if left else np.eye(order[3][0].shape[1])
    )

    def contract(seq):
        env = initial
        for j in indices:
            env = step(env, order[j], seq[j])
        return env

    def pair(i, j):
        terms = (
            [(UP.T, sites[i]), (DN.T, sites[j])]
            if left
            else [(DN, sites[j]), (UP, sites[i])]
        )
        return contract(string(terms))

    out = [
        pair(i, j) if i == j else (pair(i, j) + pair(j, i)) / np.sqrt(2)
        for i, j in PAIRS
    ]
    for spin in (UP, DN):
        out.extend(
            contract(string([(spin.T if left else spin, i)], odd_left=left))
            for i in sites
        )
    out.extend(contract([SZ if j == i else ID for j in range(4)]) for i in sites)
    return out


def wick_both(up, dn):
    # Allow small spin asymmetry due to truncation.
    def item(i, j, k, l):
        return (
            up[i, k] * dn[j, l]
            + up[i, l] * dn[j, k]
            + up[j, k] * dn[i, l]
            + up[j, l] * dn[i, k]
        ) / (2 * np.sqrt((1 + (i == j)) * (1 + (k == l))))

    return np.array([[item(i, j, k, l) for k, l in PAIRS] for i, j in PAIRS])


def observables(left, right, mag_a, mag_b):
    def matrix(i, j):
        return np.array([[a.multiply(b).sum() for b in right[i:j]] for a in left[i:j]])

    raw = matrix(0, 10)
    up, dn = matrix(10, 14), matrix(14, 18)
    spin = matrix(18, 22) - np.outer(mag_a, mag_b)
    return dict(raw=raw, up=up, down=dn, spin=spin, cumulant=raw - wick_both(up, dn))


def contract_state(path):
    with np.load(path) as z:
        n = 2 * int(z["length"])
        tensors = [[csr_matrix(b) for b in z[f"B{i}"]] for i in range(n)]
        schmidt = [z[f"S{i}"] for i in range(n)]
        mag = z["sz"]
        assert abs(z["density"].sum() - 5 * n / 6) < 1e-7 and abs(mag.sum()) < 1e-7
        results = {
            k: z[k]
            for k in [
                "energy",
                "chi",
                "density",
                "sz",
                "discarded",
                "sweep_energy",
                "length",
            ]
        }
    for i, mats in enumerate(tensors):
        norm = sum(m @ m.T for m in mats).toarray()
        np.testing.assert_allclose(norm, np.eye(len(norm)), atol=1e-7)
        np.testing.assert_allclose(
            sum(
                (m.multiply(m) @ np.ones(m.shape[1])) @ schmidt[i] ** 2 * SZ[p, p]
                for p, m in enumerate(mats)
            ),
            mag[i],
            atol=1e-8,
        )
    right = {j: block(tensors, schmidt, j, False) for j in range(4, n - 3, 2)}
    for i in range(0, n - 7, 2):
        left = block(tensors, schmidt, i, True)
        for j in range(i + 4, n - 3, 2):
            if j > i + 4:
                for site in (j - 2, j - 1):
                    mt = [a.T.tocsr() for a in tensors[site]]
                    left = [
                        step(e, mt, PAR if 10 <= k < 18 else ID)
                        for k, e in enumerate(left)
                    ]
            obs = observables(
                left, right[j], mag[i : i + 4], mag[j + np.array([2, 3, 0, 1])]
            )
            for k, m in obs.items():
                results[f"{i // 2}_{j // 2}_{k}"] = m
    np.savez_compressed(OUT / path.name, **results)
    print("contracted", path.name, flush=True)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize():
    ed = read()
    w = leading(ed[4, 2, 0, 8, 0]["cumulant"])
    rows, checks = [], []
    for path in sorted(OUT.glob("L*_chi*.npz")):
        with np.load(path) as z:
            length = int(z["length"])
            meta = dict(length=length, chi=int(z["chi"]))
            mirror = []
            for i in range(length - 3):
                for j in range(i + 2, length - 1):
                    key = f"{i}_{j}_"
                    c = z[key + "cumulant"]
                    u, s, v = np.linalg.svd(c)
                    norm2 = np.sum(s**2)
                    mirror.append(
                        np.linalg.norm(
                            c - z[f"{length - j - 2}_{length - i - 2}_cumulant"].T
                        )
                    )
                    rows.append(
                        dict(
                            **meta,
                            x=i,
                            y=j,
                            buffer=j - i - 2,
                            edge=min(i, length - j - 2),
                            sigma1=s[0],
                            optimal=s[0] ** 2 / norm2,
                            rank90=1 + np.searchsorted(np.cumsum(s * s), 0.9 * norm2),
                            fixed=(w @ c @ w) ** 2 / norm2,
                            ideal_d=(D @ c @ D) ** 2 / norm2,
                            d_signed=D @ c @ D,
                            raw_d=D @ z[key + "raw"] @ D,
                            d_left=(u[:, 0] @ D) ** 2,
                            d_right=(v[0] @ D) ** 2,
                            single_norm=np.linalg.norm(
                                (z[key + "up"] + z[key + "down"]) / 2
                            ),
                            spin_norm=np.linalg.norm(z[key + "spin"]),
                        )
                    )
            err = {}
            if length == 6:
                for k in ("raw", "cumulant"):
                    err["ed_" + k] = max(
                        np.linalg.norm(z[f"0_{r + 2}_{k}"] - ed[6, 2, 0, 8, r][k])
                        for r in range(3)
                    )
            checks.append(
                dict(
                    **meta,
                    energy=float(z["energy"]),
                    last_sweep_change=abs(np.diff(z["sweep_energy"])[-1]),
                    discarded=z["discarded"][-1],
                    mirror_abs=max(mirror),
                    max_abs_sz=max(abs(z["sz"])),
                    ed_raw=err.get("ed_raw"),
                    ed_cumulant=err.get("ed_cumulant"),
                )
            )
    write("windows.csv", rows)
    write("checks.csv", checks)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for path in sorted(CACHE.glob("L*_chi*.npz")):
        if (
            not (OUT / path.name).exists()
            or (OUT / path.name).stat().st_mtime < path.stat().st_mtime
        ):
            contract_state(path)
    summarize()
