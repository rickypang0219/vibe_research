# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Binding energies, external-field response, induced current and a two-state spectral check."""

import csv
import json

import numpy as np
from courier_exact import quadratic
from doping_run import OUT, D, F, load, mu_mid, potential
from pair_ladder import hopping
from scale_analysis import REV, metric

CASES = [(12, 22), (12, 20), (12, 18), (18, 30)]
X = np.column_stack([D, F])
Q, R = np.linalg.qr(X)
BACK = np.linalg.inv(R)


def write(name, rows):
    with (OUT / name).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def en(L, n, chi=384):
    return load(L, n, chi)["energy"]


def binding(L, n, chi):
    return 2 * en(L, n + 1, chi) - en(L, n, chi) - en(L, n + 2, chi)


def label(L, n):
    return dict(L=L, N=n, hole_fraction=1 - n / (2 * L))


def spectra(L, n, mu=None):
    E = en(L, n)
    if mu is None:
        mu = mu_mid(L, n)
    minus = en(L, n - 2) - E + 2 * mu
    plus = en(L, n + 2) - E - 2 * mu
    assert min(minus, plus) > 0
    return minus, plus


def free(L, n, r):
    i = (L - 2 - r) // 2
    h = hopping(L, 1.0) + np.diag(potential(L).ravel())

    def sites(x):
        return list(range(2 * x, 2 * x + 4))

    ca = quadratic(h, n // 2, sites(i), sites(i))["K"]
    cross = REV @ quadratic(h, n // 2, sites(i + r), sites(i))["K"]
    return ca @ X, cross @ X


def direct(L, n, r, chi=288, eta=0.04):
    obs = [load(L, n, chi, s, r, eta) for s in ("d", "F")]
    a = (L - 2 - r) // 2
    fields = np.stack([x["response"] for x in obs], axis=-1)
    return fields[a], REV @ fields[a + r]


def summary(a, c):
    # Columns are responses to d and F, respectively.
    local = X.T @ a
    remote = X.T @ c
    s, x, _ = metric(
        (local + local.T) / 2, (local + local.T) / 2, (remote + remote.T) / 2
    )
    u = X @ x
    d, f = np.diag(local)
    assert min(d, f) > 0
    return dict(
        d_local=d,
        F_local=f,
        K_dd=remote[0, 0],
        K_dF=remote[0, 1],
        K_FF=remote[1, 1],
        norm_dd=remote[0, 0] / d,
        norm_FF=remote[1, 1] / f,
        gain=remote[0, 1] / remote[0, 0] * np.sqrt(d / f) - 1,
        matched_gain=remote[1, 1] / remote[0, 0] * d / f - 1,
        sigma1=s[0],
        sigma2=s[1],
        alignment_d=(D @ u) ** 2 / (u @ u),
        alignment_F=(F @ u) ** 2 / (u @ u),
        reciprocity=np.linalg.norm(remote - remote.T) / np.linalg.norm(remote),
    )


def transition(L, n):
    return np.load(OUT / f"L{L}_N{n}_to_{n + 2}.npy")


def lowest(L, n, r, mu=None):
    i = (L - 2 - r) // 2
    minus, plus = spectra(L, n, mu)
    m, p = transition(L, n - 2), transition(L, n)
    return np.outer(REV @ m[i + r], m[i]) / minus, np.outer(REV @ p[i + r], p[i]) / plus


def compare(y, est):
    s = np.linalg.norm(est) / np.linalg.norm(y)
    cosine = np.sum(est * y) / (np.linalg.norm(est) * np.linalg.norm(y))
    return s, cosine, np.linalg.norm(est - y) / np.linalg.norm(y)


def pole_check(L, n, r, a, c):
    i = (L - 2 - r) // 2
    low, high = lowest(L, n, r)
    est = low + high
    y = c @ BACK
    scaled, cos, rel = compare(y, est @ Q)
    minus, plus = spectra(L, n)
    return dict(
        **label(L, n),
        r=r,
        minus_d=D @ low @ D,
        plus_d=D @ high @ D,
        sum_d=D @ est @ D,
        observed_d=D @ c[:, 0],
        ratio_d=(D @ est @ D) / (D @ c[:, 0]),
        ratio_F=(F @ est @ F) / (F @ c[:, 1]),
        norm_ratio=scaled,
        cosine=cos,
        relative_error=rel,
        local_d_fraction=(
            (transition(L, n - 2)[i] @ D) ** 2 / minus
            + (transition(L, n)[i] @ D) ** 2 / plus
        )
        / (D @ a[:, 0]),
    )


def parity_parts(L, n, r, mu, local, cross):
    # d-like mirror combinations (P_A +/- P_B) / sqrt(2)
    i = (L - 2 - r) // 2
    costs = spectra(L, n, mu)
    q = np.stack([transition(L, m)[[i, i + r]] @ D for m in [n - 2, n]])
    even, odd = [
        sum((q[:, 0] + sign * q[:, 1]) ** 2 / (2 * np.array(costs))) for sign in (1, -1)
    ]
    return dict(
        **label(L, n),
        r=r,
        total_even=local + cross,
        total_odd=local - cross,
        low_even=even,
        low_odd=odd,
        rest_even=local + cross - even,
        rest_odd=local - cross - odd,
        cross=cross,
        low_cross=(even - odd) / 2,
        cross_residual=cross - (even - odd) / 2,
    )


def compare_full():
    rows = []
    with np.load(OUT.parent / "scale" / "blocks.npz") as z:
        for r in (2, 4, 6, 8):
            i = (10 - r) // 2
            ref = REV @ z["K"][i + r - 1, i - 1]
            prior = json.loads(
                (OUT.parent / "scale" / "runs" / f"x{i}_0_0.06_224.json").read_text()
            )
            est = sum(lowest(12, 20, r, prior["mu"]))
            ratio, cos, rel = compare(ref, est)
            u = np.linalg.svd(ref)[2][0]
            v = np.linalg.svd(est)[2][0]
            rows.append(
                dict(
                    r=r,
                    mode_overlap=(u @ v) ** 2,
                    norm_ratio=ratio,
                    cosine=cos,
                    relative_error=rel,
                    K_dd=D @ ref @ D,
                    low_dd=D @ est @ D,
                    fit_residual=np.sqrt(max(0.0, 1 - cos * cos)),
                )
            )
    write("full.csv", rows)


def main():
    data = []
    responses = []
    poles = []
    flows = []
    parts = []
    for L, n in CASES:
        minus, plus = spectra(L, n)
        data.append(
            dict(
                **label(L, n),
                mu=mu_mid(L, n),
                cost_minus=minus,
                cost_plus=plus,
                pair_binding256=binding(L, n, 256),
                pair_binding384=binding(L, n, 384),
                charge_cost=(minus + plus) / 2,
            )
        )
        for r in [4, 6]:
            i = (L - 2 - r) // 2
            sites = np.array(load(L, n, 384)["density"]).reshape(L, 2)
            a, c = direct(L, n, r)
            responses.append(
                dict(
                    **label(L, n),
                    r=r,
                    U=8,
                    local_n=sites[i : i + 2].mean(),
                    **summary(a, c),
                )
            )
            responses.append(
                dict(**label(L, n), r=r, U=0, local_n=None, **summary(*free(L, n, r)))
            )
            poles.append(pole_check(L, n, r, a, c))
            parts.append(parity_parts(L, n, r, mu_mid(L, n), D @ a[:, 0], D @ c[:, 0]))
        if L == 12:
            rec = json.loads((OUT / f"current_N{n}.json").read_text())
            j = rec["j_cut"]
            flux = [
                rec[k]
                for k in ["j_cut", "j_left", "j_right", "j_source_A", "j_source_B"]
            ]
            a, c = direct(L, n, 4)
            flows.append(
                dict(
                    **label(L, n),
                    j=j,
                    j_scaled=j / (4 * rec["eta"] ** 2),
                    small_field=D @ c[:, 0],
                    continuity=np.ptp(flux) / abs(j),
                    delta_N=rec["N"] - n,
                )
            )
    write("parity.csv", parts)
    write("binding.csv", data)
    write("response.csv", responses)
    write("poles.csv", poles)
    write("phase.csv", flows)
    compare_full()
    verify = []
    for length, n in [(12, 20), (18, 30)]:
        for chi, eta in [(288, 0.04), (384, 0.03)]:
            if length == 12 and chi == 384:
                ys = []
                for k in ["d", "swap"]:
                    rec = json.loads(
                        (
                            OUT.parent / "scale" / "runs" / f"x2_{k}_0.03_384.json"
                        ).read_text()
                    )
                    ys.append(rec["response"])
                mat = np.stack(ys, axis=-1)
                a, c = mat[2], REV @ mat[8]
                mu = rec["mu"]
            else:
                a, c = direct(length, n, 6, chi, eta)
                mu = mu_mid(length, n)
            verify.append(dict(L=length, N=n, chi=chi, eta=eta, mu=mu, **summary(a, c)))
    write("sensitivity.csv", verify)
    records = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
    write(
        "diagnostics.csv",
        [
            {
                k: r[k]
                for k in (
                    "L",
                    "n",
                    "chi",
                    "key",
                    "r",
                    "N",
                    "energy",
                    "sweeps",
                    "discarded",
                    "last_change",
                    "norm_error",
                )
            }
            for r in records
        ],
    )


if __name__ == "__main__":
    main()
