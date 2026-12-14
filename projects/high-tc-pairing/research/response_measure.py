# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1", "numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Local d-pair spectral weight and normalized spatial overlaps at fixed N."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from ladder_correlations import (
    DN,
    ID,
    PAR,
    UP,
    block,
    observables,
    step,
    string,
    wick_both,
)
from pair_ladder import PAIRS, D
from response_run import CACHE, DEST, REGIONS, profile
from scipy.sparse import csr_matrix, eye

OUT = Path(__file__).with_name("response")


def local(tensors, schmidt, start):
    """Contract the two halves of a 4-site block separately, caching common strings."""
    mats = tensors[start : start + 4]

    @lru_cache(None)
    def half(left, ops):
        if not ops:
            return (
                csr_matrix(np.diag(schmidt[start] ** 2))
                if left
                else eye(mats[-1][0].shape[1], format="csr")
            )
        at = len(ops) - 1 if left else 4 - len(ops)
        tr = [a.T.tocsr() for a in mats[at]] if left else mats[at]
        return step(
            half(left, ops[:-1]), tr, np.frombuffer(ops[-1], dtype=float).reshape(4, 4)
        )

    def ev(seq):
        keys = tuple(o.tobytes() for o in seq)
        return half(True, keys[:2]).multiply(half(False, keys[3:1:-1])).sum()

    assert abs(ev([ID] * 4) - 1) < 1e-8
    ops = [
        (D[k] / np.sqrt(2), string([(DN, y), (UP, x)]))
        for k, (i, j) in enumerate(PAIRS)
        if D[k]
        for x, y in [(i, j), (j, i)]
    ]
    weight = sum(
        a * b * ev([p.T @ q for p, q in zip(u, v)]) for a, u in ops for b, v in ops
    )

    def rho(spin):
        return np.array(
            [[ev(string([(spin.T, i), (spin, j)])) for j in range(4)] for i in range(4)]
        )

    up, dn = rho(UP), rho(DN)
    half.cache_clear()
    return weight, weight - D @ wick_both(up, dn) @ D, np.diag(up + dn)


def evaluate(path):
    with np.load(path) as z:
        L = int(z["length"])
        tensors = [[csr_matrix(b) for b in z[f"B{i}"]] for i in range(2 * L)]
        schmidt = [z[f"S{i}"] for i in range(2 * L)]
        mag = z["sz"]
        dens = z["density"]
        meta = dict(
            chi=int(z["chi"]),
            energy=float(z["energy"]),
            discarded=z["discarded"][-1],
            max_sz=max(abs(mag)),
            mirror=max(abs(dens - dens[::-1])),
        )
        if "mu" in z:
            area, v, chi, shift = path.stem.split("_")
            np.testing.assert_allclose(z["mu"], -float(v) * profile(area))
            assert meta["chi"] == int(chi) and int(z["shift"]) == int(shift)
    assert abs(dens.sum() - 5 * L / 3) < 1e-7 and abs(mag.sum()) < 1e-7
    for mats in tensors:
        norm = sum(m @ m.T for m in mats).toarray()
        np.testing.assert_allclose(norm, np.eye(len(norm)), atol=1e-7)
    i, j = L - 6, L + 2
    left = block(tensors, schmidt, i, True)
    right = block(tensors, schmidt, j, False)
    for site in range(i + 4, j):
        mt = [a.T.tocsr() for a in tensors[site]]
        left = [step(e, mt, PAR if 10 <= k < 18 else ID) for k, e in enumerate(left)]
    obs = observables(left, right, mag[i : i + 4], mag[j + np.array([2, 3, 0, 1])])
    for tag, x in [("A", i), ("B", j)]:
        weight, excess, n = local(tensors, schmidt, x)
        np.testing.assert_allclose(n, dens[x : x + 4], atol=1.0e-8)
        meta["W_" + tag] = weight
        meta["local_C_" + tag] = excess
    scale = np.sqrt(meta["W_A"] * meta["W_B"])
    raw = D @ obs["raw"] @ D
    c = obs["cumulant"]
    s = np.linalg.svd(c, compute_uv=False)
    assert abs(raw) <= scale + 1.0e-10
    meta.update(
        W=scale,
        local_C=(meta["local_C_A"] + meta["local_C_B"]) / 2,
        M=raw,
        C=D @ c @ D,
        Q=raw / scale,
        sigma1=s[0],
        d_share=(D @ c @ D) ** 2 / (s @ s),
        rank1=s[0] ** 2 / (s @ s),
        single=np.linalg.norm((obs["up"] + obs["down"]) / 2),
        spin=np.linalg.norm(obs["spin"]),
    )
    if L == 12:
        for name, rungs in REGIONS.items():
            meta["h_" + name] = 1 - dens.reshape(-1, 2)[rungs].mean()
    return meta, dict(**{"matrix_" + k: m for k, m in obs.items()}, density=dens)


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    paths = [CACHE / f"L12_chi{chi}.npz" for chi in (256, 512, 768)] + sorted(
        DEST.glob("*.npz")
    )
    for path in paths:
        if path.parent == CACHE:
            area, v, shift = "base", 0.0, 0
        else:
            area, v, _, shift = path.stem.split("_")
        store = OUT / (path.stem + ".npz")
        if not store.exists() or store.stat().st_mtime < path.stat().st_mtime:
            print(path.name, flush=True)
            meta, mat = evaluate(path)
            np.savez_compressed(store, **meta, **mat)
        with np.load(store) as z:
            row = dict(
                area=area,
                v=float(v),
                shift=int(shift),
                **{k: z[k].item() for k in z if not z[k].ndim},
            )
        rows.append(row)
    save("measurements.csv", rows)
    diffs = []
    for hi in rows:
        if hi["v"] <= 0:
            continue
        lo = next(
            (
                r
                for r in rows
                if r["area"] == hi["area"]
                and r["v"] == -hi["v"]
                and r["chi"] == hi["chi"]
                and r["shift"] == hi["shift"]
            ),
            None,
        )
        if lo is None:
            continue
        diff = {
            k: (hi[k] - lo[k]) / (2 * hi["v"])
            for k in (
                "W",
                "local_C",
                "M",
                "C",
                "Q",
                "sigma1",
                "d_share",
                "h_gap",
                "h_blocks",
                "h_outside",
                "spin",
                "single",
            )
        }

        def expectation(row):
            field = profile(row["area"])
            return sum(
                2 * field[rungs, 0].sum() * (1 - row["h_" + name])
                for name, rungs in REGIONS.items()
            )

        slope = (hi["energy"] - lo["energy"]) / (2 * hi["v"])
        assert expectation(hi) - 1.0e-4 <= slope <= expectation(lo) + 1.0e-4
        diffs.append(
            dict(
                area=hi["area"],
                step=hi["v"],
                chi=hi["chi"],
                shift=hi["shift"],
                energy_slope=slope,
                **diff,
            )
        )
    if diffs:
        save("slopes.csv", diffs)


if __name__ == "__main__":
    main()
