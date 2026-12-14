# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Local transition vectors predict leading pair-response directions."""

import csv
import json
from itertools import combinations, permutations

import numpy as np
from doping_analysis import CASES, direct, lowest, spectra, transition
from doping_run import PAIRS, D, F, mu_mid, potential
from geometry_probe import OUT, path, shapes
from pair_ladder import hopping
from scale_analysis import REV, metric, strength


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def frame(L, n, i, mu=None):
    a, b = spectra(L, n, mu)
    w = np.stack(
        [transition(L, n - 2)[i] / np.sqrt(a), transition(L, n)[i] / np.sqrt(b)], axis=1
    )
    u, s, _ = np.linalg.svd(w, full_matrices=False)
    u[:, 0] *= 1 if u[:, 0] @ D >= 0 else -1
    return u, s, w


def angle(x, y):
    return np.degrees(
        np.arccos(np.clip(abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)), 0, 1))
    )


def atlas():
    rows = []
    for L, n in CASES:
        for i in range(L - 1):
            u, s, w = frame(L, n, i)
            v = u[:, 0]
            rows.append(
                dict(
                    L=L,
                    n=n,
                    start=i,
                    strength=s[0] ** 2,
                    gap_ratio=(s[1] / s[0]) ** 2,
                    d_angle=angle(v, D),
                    step_angle=angle(v, frame(L, n, i - 1)[0][:, 0]) if i else None,
                    addition_removal_angle=angle(w[:, 0], w[:, 1]),
                    **{f"p{a}{b}": x for x, (a, b) in zip(v, PAIRS)},
                )
            )
    write("atlas.csv", rows)


def rotation(c, est):
    # Two singular equations, projected transverse to the approximate rank-one frame.
    u, s, v = np.linalg.svd(c)
    x, d, y = np.linalg.svd(est)
    x, y = x[:, 0], y[0]
    left = np.eye(len(x)) - np.outer(x, x)
    right = np.eye(len(y)) - np.outer(y, y)
    a = x @ c @ y
    b = np.linalg.norm(x @ c @ right)
    g = np.linalg.norm(left @ c @ y)
    h = np.linalg.norm(left @ c @ right, ord=2)
    gap = abs(a) - h
    observed = max(angle(x, u[:, 0]), angle(y, v[0]))
    bound = np.degrees(np.arcsin(min(1.0, max(b, g) / gap))) if gap > 0 else 90.0
    return dict(
        amplitude=a,
        estimated=d[0],
        amplitude_delta=a - d[0],
        row_mix=b,
        col_mix=g,
        transverse=h,
        observed_deg=observed,
        bound_deg=bound,
    )


def grid():
    with np.load(OUT.parent / "scale" / "blocks.npz") as z:
        k = z["K"]
        free = z["free"]
    mu = json.loads((OUT.parent / "scale/runs/x3_0_0.06_224.json").read_text())["mu"]
    frames = {i: frame(12, 20, i, mu) for i in range(1, 10)}
    links = [
        (i, j) for i, j in combinations(range(1, 10), 2) if j - i >= 2 and i + j <= 10
    ]

    def leading(i):
        return frames[i][0][:, 0]

    vec = np.stack([leading(i) for i in frames])
    pooled = np.linalg.svd(vec, full_matrices=False)[2][0]
    common = np.linalg.svd(
        np.column_stack([frames[i][2] for i in frames]), full_matrices=False
    )[0][:, :2]
    static = np.linalg.qr(np.column_stack([D, F]))[0]
    # At U=0 the lowest transitions are removal from HOMO and addition to LUMO.
    levels, orbitals = np.linalg.eigh(hopping(12, 1.0) + np.diag(potential(12).ravel()))
    assert np.min(np.diff(levels[8:12])) > 1.0e-6

    def noninteracting(i):
        a = orbitals[2 * i : 2 * i + 4, 9:11]
        w = np.stack([a[k] * a[l] * np.sqrt(2 - (k == l)) for k, l in PAIRS])
        return np.linalg.svd(w, full_matrices=False)[0]

    rows = []
    bounds = []
    for i, j in links:
        a, b, c = k[i - 1, i - 1], k[j - 1, j - 1], k[j - 1, i - 1]
        u, s, vt = np.linalg.svd(c)
        v = vt[0]
        ref = u[:, 0]
        qa, _, wa = frames[i]
        qb, _, wb = frames[j]
        x, y = qa[:, 0], qb[:, 0]
        est = wb @ wa.T
        bounds.append(dict(i=i, j=j, r=j - i, **rotation(c, est)))
        w, _, z = np.linalg.svd(est)
        t = metric(a, b, c)[0][0]
        inside = metric(qa.T @ a @ qa, qb.T @ b @ qb, qb.T @ c @ qa)[0][0]
        cross = y @ c @ x
        fc = free[j - 1, i - 1]
        fa, fb = noninteracting(i), noninteracting(j)
        fn = np.linalg.norm(fc, 2)
        projection = cross * np.outer(y, x)
        rows.append(
            dict(
                i=i,
                j=j,
                r=j - i,
                s1=s[0],
                s2=s[1],
                share=s[0] ** 2 / (s @ s),
                source_angle=angle(x, v),
                target_angle=angle(y, ref),
                signed=cross / s[0],
                local=abs(cross) / s[0],
                fixed_d=abs(D @ c @ D) / s[0],
                fixed_F=abs(F @ REV @ c @ F) / s[0],
                pooled=abs(pooled @ c @ pooled) / s[0],
                pair_specific=abs(w[:, 0] @ c @ z[0]) / s[0],
                in_plane=np.linalg.norm(qb.T @ c @ qa, 2) / s[0],
                fixed_plane=np.linalg.norm(static.T @ REV @ c @ static, 2) / s[0],
                common_plane=np.linalg.norm(common.T @ c @ common, 2) / s[0],
                free_local=abs(fb[:, 0] @ fc @ fa[:, 0]) / fn,
                free_plane=np.linalg.norm(fb.T @ fc @ fa, 2) / fn,
                normalized=abs(strength(a, b, c, x, y)) / t,
                norm_plane=inside / t,
                norm_d=abs(strength(a, b, c, D, D)) / t,
                norm_F=abs(strength(a, b, c, F, REV @ F)) / t,
                full_error=np.linalg.norm(c - est) / np.linalg.norm(c),
                adjusted_error=np.linalg.norm(c - projection) / np.linalg.norm(c),
                optimal_error=np.linalg.norm(s[1:]) / np.linalg.norm(s),
            )
        )
    write("links.csv", rows)
    write("angles.csv", bounds)
    # Reassign the four left frames, with their mirrors on the right, keeping center fixed.
    trials = []
    for p in permutations(range(1, 5)):
        ids = {i: j for i, j in enumerate(p, 1)}
        ids.update({10 - i: 10 - j for i, j in list(ids.items())})
        ids[5] = 5
        scores = [
            abs(leading(ids[r["j"]]) @ k[r["j"] - 1, r["i"] - 1] @ leading(ids[r["i"]]))
            / r["s1"]
            for r in rows
        ]
        trials.append(
            dict(order="".join(map(str, p)), mean=np.mean(scores), worst=min(scores))
        )
    write("shuffle.csv", trials)


def transfer():
    rows = []
    z = np.column_stack([frame(12, 20, i)[2] for i in range(1, 10)])
    base = np.linalg.svd(z, full_matrices=False)[0][:, :2]
    for L, n in CASES:
        for r in [4, 6]:
            i = (L - 2 - r) // 2
            u = REV @ frame(L, n, i + r)[0]
            target = direct(L, n, r)[1]
            for name, v in zip(("d", "F"), target.T):
                rows.append(
                    dict(
                        L=L,
                        n=n,
                        r=r,
                        source=name,
                        norm=np.linalg.norm(v),
                        angle=angle(u[:, 0], v),
                        local=(u[:, 0] @ v) ** 2 / (v @ v),
                        plane=np.linalg.norm(u.T @ v) ** 2 / (v @ v),
                        common=(base[:, 0] @ v) ** 2 / (v @ v),
                        common_plane=np.linalg.norm(base.T @ v) ** 2 / (v @ v),
                        fixed_d=(D @ v) ** 2 / (v @ v),
                        fixed_F=(F @ v) ** 2 / (v @ v),
                    )
                )
    write("transfer.csv", rows)


def experiments():
    rows = []
    for r, names, eta, chi in [
        (4, ["d", "pole", "null"], 0.04, 288),
        (6, ["d", "pole", "null"], 0.04, 288),
        (4, ["d", "null"], 0.02, 384),
    ]:
        est = sum(lowest(12, 20, r))
        for name in names:
            v = shapes(r)[name]
            even, odd = [
                json.loads(path(r, name, sign, eta, chi).read_text())
                for sign in (1, -1)
            ]
            for sign, rec in [(1, even), (-1, odd)]:
                np.testing.assert_allclose(rec["v"], v, atol=1.0e-10)
                np.testing.assert_allclose(
                    rec["source"],
                    eta
                    / np.sqrt(2)
                    * np.r_[v, np.zeros(10 * (r // 2 - 1)), sign * REV @ v],
                    atol=1.0e-11,
                )
                assert rec["mu"] == mu_mid(12, 20)
            even, odd = map(lambda t: np.array(t["response"]), (even, odd))
            out = (even - odd) / 2
            local = (even + odd) / 2
            rows.append(
                dict(
                    r=r,
                    source=name,
                    eta=eta,
                    chi=chi,
                    even=v @ even,
                    odd=v @ odd,
                    cross=v @ out,
                    local=v @ local,
                    normalized=v @ out / (v @ local),
                    low=v @ est @ v,
                    norm_out=np.linalg.norm(out),
                    d_readout=D @ out,
                    toward_pole=shapes(r)["pole"] @ out,
                    single_d=D @ direct(12, 20, r)[1][:, 0] if name == "d" else None,
                )
            )
    write("parity.csv", rows)


if __name__ == "__main__":
    atlas()
    grid()
    transfer()
    experiments()
