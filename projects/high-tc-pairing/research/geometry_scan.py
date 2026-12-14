# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1"]
# ///
"""Track the angle between pair removal and addition on the 2 x 6 ladder."""

import argparse
import csv

import numpy as np
from geometry_spectrum import OUT, sector
from pair_ladder import pair_states


def scan(u, n=5, uniform=False):
    prefix = "uniform" if uniform else "angle" if n == 5 else f"N{2 * n}"
    dest = OUT / f"{prefix}_U{u}.csv"
    site = np.repeat(
        [0.15 * 0.14927 / 2] * 2 + [0.15] * 2 + [0.15 * 0.14927 / 2] * 2, 2
    )
    if uniform:
        site *= 0
    _, ops, e0, psi = sector(6, n, u, site)
    _, _, em, m = sector(6, n - 1, u, site)
    _, extra, ep, p = sector(6, n + 1, u, site)
    rows = []
    for i in range(5):
        sites = list(range(2 * i, 2 * i + 4))
        state = psi.reshape(ops[0].shape[1], -1)
        a = pair_states(ops, state, sites) @ m
        b = pair_states([z.T for z in extra], state, sites) @ p
        cosine = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        s = np.linalg.svd(np.column_stack([a, b]), compute_uv=False)
        ix = [1, 2, 3, 5, 6, 8]
        z = abs(a[ix] @ b[ix]) / (np.linalg.norm(a[ix]) * np.linalg.norm(b[ix]))
        rows.append(
            dict(
                U=u,
                i=i,
                N=2 * n,
                uniform=int(uniform),
                bond_angle=np.degrees(np.arccos(np.clip(z, 0, 1))),
                angle=np.degrees(np.arccos(np.clip(cosine, 0, 1))),
                overlap2=cosine**2,
                minus=np.linalg.norm(a),
                plus=np.linalg.norm(b),
                rank1=s[0] ** 2 / (s @ s),
                cost=(em + ep) / 2 - e0,
            )
        )
    OUT.mkdir(exist_ok=True)
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(u, np.round([r["angle"] for r in rows], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("u", nargs="+", type=int)
    parser.add_argument(
        "--control", choices=["uniform", "N8", "N4", "main"], default="main"
    )
    args = parser.parse_args()
    for u in args.u:
        scan(u, {"N4": 2, "N8": 4}.get(args.control, 5), args.control == "uniform")
