# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Local metric, distance scan, and a two-level projection of the measured response."""

import csv
import json

import numpy as np
from courier_analysis import fit
from courier_exact import quadratic
from courier_probe import INDICES, transfer_vector
from courier_probe import OUT as PREV
from pair_ladder import PAIRS, D, hopping
from response_run import profile
from scale_probe import AREA, OUT, V
from scipy.linalg import block_diag

REV = np.eye(10)[[PAIRS.index(tuple(sorted((i ^ 2, j ^ 2)))) for i, j in PAIRS]]
I = np.eye(10)
F = transfer_vector(AREA, V, "swap")
LOCATIONS = range(1, 10)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def get(x, k, eta=0.06, chi=224):
    p = OUT / "runs" / f"x{x}_{k}_{eta}_{chi}.json"
    rec = json.loads(p.read_text())
    assert (
        rec["start"],
        rec["key"],
        rec["chi"],
        rec["eta"],
        rec["area"],
        rec["v"],
    ) == (x, str(k), chi, eta, AREA, V)
    return rec


def measured():
    raw = {}
    for a in range(1, 6):
        records = {str(k): get(a, k) for k in INDICES}
        for b in LOCATIONS:
            # Indices (receiver, source), both in ordinary increasing site order.
            cols = {
                k: dict(source=r["source"], response=r["response"][b])
                for k, r in records.items()
            }
            raw[b, a] = fit(cols)[0]
    for a in range(6, 10):
        for b in LOCATIONS:
            raw[b, a] = REV @ raw[10 - b, 10 - a] @ REV
    mirrored = {
        (b, a): 0.5 * (m + REV @ raw[10 - b, 10 - a] @ REV) for (b, a), m in raw.items()
    }
    return raw, {(b, a): 0.5 * (m + mirrored[a, b].T) for (b, a), m in mirrored.items()}


def reference():
    h = hopping(12, 1.0) + np.diag(V * profile(AREA).ravel())

    def sites(a):
        return list(range(2 * a, 2 * a + 4))

    return {
        (b, a): quadratic(h, 10, sites(b), sites(a))["K"]
        for a in LOCATIONS
        for b in LOCATIONS
    }


def inverse_root(m, cut=1e-8):
    e, w = np.linalg.eigh((m + m.T) / 2)
    if e[0] <= 0:
        raise ValueError(f"indefinite local block {e}")
    mask = e > cut * e[-1]
    return (w[:, mask] / np.sqrt(e[mask])) @ w[:, mask].T


def metric(a, b, c, cut=1.0e-8):
    # C maps A to B. Return unit local-cost coefficient vectors in the original basis.
    l, r = inverse_root(b, cut), inverse_root(a, cut)
    u, s, v = np.linalg.svd(l @ c @ r, full_matrices=False)
    return s, r @ v[0], l @ u[:, 0]


def norm(m, x):
    return float(np.sqrt(x @ m @ x))


def strength(a, b, c, x, y):
    return float((y @ c @ x) / (norm(a, x) * norm(b, y)))


def block(k, bs, aa):
    return np.block([[k[b, a] for a in aa] for b in bs])


def group(k, aa, bb):
    # Local orientation of every receiving plaquette points towards the source.
    rev = block_diag(*([REV] * len(bb)))
    return block(k, aa, aa), rev @ block(k, bb, bb) @ rev, rev @ block(k, bb, aa)


def distances(k, U):
    rows = []
    for i in LOCATIONS:
        for j in LOCATIONS:
            if j - i < 2 or i + j > 10:
                continue
            a, b, c = group(k, [i], [j])
            s, x, _ = metric(a, b, c)
            p, _, _ = metric(a, b, c, 0.1)
            q = np.linalg.qr(np.column_stack((D, F)))[0]
            sub, _, _ = metric(q.T @ a @ q, q.T @ b @ q, q.T @ c @ q)
            ss = np.linalg.svd(c, compute_uv=False)
            base = strength(a, b, c, D, D)
            row = dict(
                U=U,
                i=i,
                j=j,
                r=j - i,
                centered=int(i + j == 10),
                s1=s[0],
                s2=s[1],
                ratio=s[1] / s[0],
                rank1=s[0] ** 2 / (s @ s),
                raw_rank1=ss[0] ** 2 / (ss @ ss),
                s1_cut10=p[0],
                signed_opt=strength(a, b, c, x, x),
                opt_d_overlap=(x @ D) ** 2 / (x @ x),
                opt_F_overlap=(x @ F) ** 2 / (x @ x),
                metric_F_overlap=(x @ a @ F) ** 2 / (F @ a @ F),
                D_D=base,
                D_F=strength(a, b, c, F, D),
                F_F=strength(a, b, c, F, F),
                raw_D_D=D @ c @ D,
                raw_D_F=D @ c @ F,
                raw_F_F=F @ c @ F,
                fixed_raw=(D @ c @ F) / (D @ c @ D),
                fixed_norm=strength(a, b, c, F, D) / base,
                matched_norm=strength(a, b, c, F, F) / base,
                capture_both=sub[0] / s[0],
                capture_d=abs(base) / s[0],
                capture=abs(strength(a, b, c, F, F)) / s[0],
                cost_ratio=norm(a, F) / norm(a, D),
                joint_min=np.linalg.eigvalsh(np.block([[a, c.T], [c, b]]))[0],
            )
            rows.append(row)
    return rows


def closure(k, U):
    rows = []
    for i in (3, 2, 1):
        j = 10 - i
        a, b, c = group(k, [i], [j])
        l, r = inverse_root(b), inverse_root(a)
        true = l @ c @ r
        left = k[5, i]
        right = REV @ k[j, 5]
        mid = k[5, 5]
        for name, q in [("all", I), ("F", F[:, None]), ("d", D[:, None])]:
            via = right @ q @ np.linalg.solve(q.T @ mid @ q, q.T @ left)
            pred = l @ via @ r
            rows.append(
                dict(
                    U=U,
                    r=j - i,
                    mid=name,
                    relative_residual=np.linalg.norm(true - pred)
                    / np.linalg.norm(true),
                    norm_ratio=np.linalg.norm(pred) / np.linalg.norm(true),
                    F_ratio=(F @ via @ F) / (F @ c @ F),
                    joint_min=np.linalg.eigvalsh(block(k, [i, 5, j], [i, 5, j]))[0],
                )
            )
    return rows


def hierarchy(k, U):
    a, b, c = group(k, [1, 3], [9, 7])
    s, x, y = metric(a, b, c)
    rows = []
    with np.load(PREV / "holdW_-0.15.npz") as z:
        ev, w = np.linalg.eigh(z["free"])
    free = w[:, np.argmax(abs(ev))]
    _, mid, _ = metric(*group(k, [3], [7]))
    mid = mid / np.linalg.norm(mid)
    for name, q in [
        ("all", I),
        ("F", F[:, None]),
        ("d", D[:, None]),
        ("free_prior", free[:, None]),
        ("local_opt", mid[:, None]),
        ("both", np.linalg.qr(np.column_stack((F, D)))[0]),
    ]:
        z = block_diag(q, q)
        t, u, v = metric(z.T @ a @ z, z.T @ b @ z, z.T @ c @ z)
        p = z @ u
        if p[10:] @ D < 0:
            p = -p
        assert np.isclose(abs(strength(a, b, c, p, p)), t[0], atol=1e-7)
        assert t[0] <= s[0] + 1e-10
        rows.append(
            dict(
                U=U,
                basis=name,
                n=z.shape[1],
                s1=t[0],
                s2=t[1],
                retained=t[0] / s[0],
                uniform=abs(strength(a, b, c, np.tile(q[:, 0], 2), np.tile(q[:, 0], 2)))
                if q.shape[1] == 1
                else None,
                inner_only=abs(
                    strength(
                        a,
                        b,
                        c,
                        np.r_[np.zeros(10), q[:, 0]],
                        np.r_[np.zeros(10), q[:, 0]],
                    )
                )
                if q.shape[1] == 1
                else None,
                outer_norm=np.linalg.norm(p[:10]) / np.linalg.norm(p),
                inner_norm=np.linalg.norm(p[10:]) / np.linalg.norm(p),
                outer_over_inner=(p[:10] @ q[:, 0]) / (p[10:] @ q[:, 0])
                if q.shape[1] == 1
                else None,
                joint_min=np.linalg.eigvalsh(np.block([[a, c.T], [c, b]]))[0],
            )
        )
    return rows


def scan(i, eta, chi):
    y, z = [np.array(get(i, key, eta, chi)["response"]) for key in ("d", "swap")]
    a, b = y[i] @ D, z[i] @ F
    return [
        dict(
            i=i,
            j=j,
            r=j - i,
            eta=eta,
            chi=chi,
            local_d=a,
            local_F=b,
            raw_DD=y[j] @ D,
            raw_DF=z[j] @ D,
            fixed_raw=(z[j] @ D) / (y[j] @ D),
            fixed_norm=(z[j] @ D) / (y[j] @ D) * np.sqrt(a / b),
        )
        for j in range(i + 2, 10)
    ]


def direct(k):
    rows = []
    for i in (1, 2, 3, 4):
        a, b, c = group(k, [i], [10 - i])
        data = {}
        for key, u in [("d", D), ("swap", F)]:
            r = get(i, key, 0.04, 288)
            np.testing.assert_allclose(r["source"], u, atol=1.0e-10)
            y = np.array(r["response"])
            data[key] = (u @ y[i], REV @ y[10 - i])
        dd, y = data["d"]
        ff, z = data["swap"]
        scale = np.sqrt(dd / ff)
        rows.append(
            dict(
                i=i,
                r=10 - 2 * i,
                local_d=dd,
                local_F=ff,
                raw_d=D @ y,
                raw_F=F @ z,
                fixed_raw=D @ z / (D @ y),
                fixed_norm=D @ z / (D @ y) * scale,
                matched_norm=(F @ z) / (D @ y) * scale**2,
                reciprocity=abs((D @ z) / (F @ y) - 1),
                d_error=np.linalg.norm(c @ D - y) / np.linalg.norm(y),
                F_error=np.linalg.norm(c @ F - z) / np.linalg.norm(z),
            )
        )
    return sorted(rows, key=lambda z: z["r"])


def main():
    free = reference()
    raw, k = measured()
    diagnostics = []
    for (b, a), m in raw.items():
        if a > 5 or (b != a and abs(a - b) < 2):
            continue
        e = np.linalg.eigvalsh(k[a, a])
        diagnostics.append(
            dict(
                a=a,
                b=b,
                local_min=e[0],
                local_max=e[-1],
                asymmetry=np.linalg.norm(m - raw[a, b].T) / np.linalg.norm(m),
                correction=np.linalg.norm(m - k[b, a]) / np.linalg.norm(m),
            )
        )
    write("checks.csv", diagnostics)
    checks = []
    for path in sorted((OUT / "runs").glob("*.json")):
        rec = json.loads(path.read_text())
        checks.append(
            {
                s: rec[s]
                for s in (
                    "start",
                    "key",
                    "chi",
                    "eta",
                    "N",
                    "norm_error",
                    "last_change",
                    "discarded",
                )
            }
        )
    write("runs.csv", checks)
    write("distances.csv", distances(k, 8) + distances(free, 0))
    write("hierarchy.csv", hierarchy(k, 8) + hierarchy(free, 0))
    write("closure.csv", closure(k, 8) + closure(free, 0))
    np.savez_compressed(
        OUT / "blocks.npz",
        **{
            name: np.stack([[q[b, a] for a in LOCATIONS] for b in LOCATIONS])
            for name, q in [("K", k), ("free", free), ("raw", raw)]
        },
        F=F,
        D=D,
    )
    write("direct.csv", direct(k))
    write(
        "scan.csv",
        [r for i in (1, 2, 3, 4) for r in scan(i, 0.04, 288)]
        + scan(1, 0.03, 384)
        + scan(2, 0.03, 384),
    )


if __name__ == "__main__":
    main()
