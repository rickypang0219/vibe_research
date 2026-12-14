# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "matplotlib==3.11.2","physics-tenpy==1.1.1"]
# ///
"""Paired contrasts, free-fermion reference, and responses of held-out fields."""

import csv

import numpy as np
from pair_ladder import D, hopping, wick
from response_measure import OUT, save
from response_run import MIX, profile


def free(area, v):
    h = hopping(12, 1.0) + np.diag(v * profile(area).ravel())
    e, u = np.linalg.eigh(h)
    assert e[10] - e[9] > 1e-8
    g = u[:, :10] @ u[:, :10].T
    a = [6, 7, 8, 9]
    b = [16, 17, 14, 15]

    def pair(x, y):
        return D @ wick(g[np.ix_(x, y)]) @ D

    w = np.sqrt(pair(a, a) * pair(b, b))
    return dict(W=w, M=pair(a, b), Q=pair(a, b) / w, C=0.0)


def compare():
    with (OUT / "measurements.csv").open() as f:
        values = {
            (r["area"], int(r["chi"]), float(r["v"])): {
                k: float(v) for k, v in r.items() if k != "area"
            }
            for r in csv.DictReader(f)
        }
    changes = []
    for area, chi, v in sorted(values):
        if v <= 0:
            continue
        a, b = values[area, chi, -v], values[area, chi, v]
        row = dict(area=area, chi=chi, step=v)
        for k in ("W", "Q", "M", "C", "local_C", "d_share", "sigma1", "single", "spin"):
            row[k + "_pct"] = 100 * (b[k] / a[k] - 1)
        for k in ("W", "Q", "M"):
            row[k + "_free_pct"] = 100 * (free(area, v)[k] / free(area, -v)[k] - 1)
        for k in ("W", "Q", "M", "C"):
            row[k + "_delta"] = b[k] - a[k]
            pred = 0.0
            if area in MIX:
                for name, weight in zip(("gap", "blocks"), MIX[area]):
                    pred += (
                        weight
                        * v
                        / 0.2
                        * (values[name, 512, 0.2][k] - values[name, 512, -0.2][k])
                    )
            row[k + "_pred"] = pred if area in MIX else ""
        changes.append(row)
    save("contrasts.csv", changes)
    return values, changes


def plot(values, changes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, blue, red, green, grey = "#152d42", "#235c99", "#b34a2c", "#008377", "#637689"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ced8df",
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig = plt.figure(figsize=(12.9, 7.7))
    fig.text(
        0.07,
        0.938,
        "Can local pair weight and spatial overlap move separately?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.07,
        0.89,
        "Open 2 × 12 Hubbard ladder   /   U = 8t   /   20 electrons   /   fixed d-like operators on blocks A and B",
        color=grey,
    )
    left = fig.add_axes([0.085, 0.165, 0.40, 0.59])
    right = fig.add_axes([0.595, 0.165, 0.365, 0.59])
    left.set_title("A    Single-region fields", loc="left", pad=16, weight="bold")
    for area, c, lab in [
        ("blocks", red, "Blocks A + B"),
        ("gap", green, "Between A and B"),
        ("outside", blue, "Outer control"),
    ]:
        vs = [-0.2, -0.1, 0, 0.1, 0.2]
        xy = np.array(
            [[values[area if v else "base", 512, v][k] for k in ["W", "Q"]] for v in vs]
        )
        x, y = xy[:, 0], xy[:, 1] * 1000
        left.plot(x, y, "o-", color=c, label=lab, lw=2, ms=5)
        for i, sign in [(0, "−"), (-1, "+")]:
            left.annotate(
                sign,
                (x[i], y[i]),
                xytext=(3, 4),
                textcoords="offset points",
                c=c,
                weight="bold",
                fontsize=14,
            )
    left.set_xlim(0.166, 0.23)
    left.set_ylim(6.5, 12.9)
    left.set_xlabel("Local pair weight W")
    left.set_ylabel("Normalized overlap Q  (× 10⁻³)")
    left.legend(loc="upper right", frameon=False, fontsize=9)
    left.grid(alpha=0.2)
    right.set_title("B    Two new combined fields", loc="left", pad=16, weight="bold")
    right.axhline(0, color=grey, lw=1)
    for j, chi in enumerate([512, 768]):
        opts = [
            next(r for r in changes if r["area"] == name and r["chi"] == chi)
            for name in MIX
        ]
        vals = [r[k + "_pct"] for r in opts for k in ("W", "Q")]
        bars = right.bar(
            np.array([0, 1, 2.5, 3.5]) + (j - 0.5) * 0.38,
            vals,
            width=0.36,
            color=[grey, green][j],
            label=f"χ = {chi}",
        )
        right.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    right.set_xticks([0, 1, 2.5, 3.5], ["W", "Q", "W", "Q"])
    right.set_ylabel("Change from −0.15t to +0.15t (%)")
    right.set_ylim(-34, 57)
    right.text(0.5, -29, "Target stable W", ha="center", size=10, weight="bold")
    right.text(3, -29, "Target stable Q", ha="center", size=10, weight="bold")
    right.axvline(1.75, ls=":", color=grey, lw=1)
    right.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(
        0.07,
        0.045,
        "A: ± marks the sign of the electron potential at |v| = 0.2t.   B: coefficients fitted at χ = 512. Both tests use new potentials. Q is a static overlap.",
        size=10,
        color=grey,
    )
    fig.savefig(OUT / "control.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    data, rows = compare()
    if sum(r["area"] in MIX for r in rows) == 4:
        plot(data, rows)
