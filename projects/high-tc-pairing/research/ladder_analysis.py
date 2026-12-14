# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "matplotlib==3.11.2"]
# ///
"""Apply filters learned on 2x4 to 2x6 without refitting. Regenerate the figure."""

import csv

import numpy as np
from pair_ladder import OUT, PAIRS, D, write_csv


def read():
    with (OUT / "spectra.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(OUT / "matrices.npz") as data:
        return {
            (
                int(r["length"]),
                int(r["holes"]),
                float(r.get("tp", 0)),
                int(r["U"]),
                int(r["buffer"]),
            ): {
                c: data[r["key"] + "_" + c]
                for c in ("cumulant", "raw", "wick", "gramL", "gramR")
            }
            for r in rows
            if r["channel"] == "cumulant" and float(r["bridge"]) == 1
        }


def leading(m):
    u, s, v = np.linalg.svd(m)
    assert s[0] > s[1] + 1e-9
    return u[:, 0] if u[:, 0] @ D >= 0 else -u[:, 0]


def whiten(g, ratio=1e-3):
    eig, v = np.linalg.eigh(g)
    ridge = ratio * eig[-1]
    return (v / np.sqrt(eig + ridge)) @ v.T


def assess(data):
    fixed = leading(data[4, 2, 0, 8, 0]["cumulant"])
    rows = []
    for (length, holes, tp, u, gap), b in sorted(data.items()):
        if length != 6 or u == 0:
            continue
        matched = leading(data[4, 2, 0, u, 0]["cumulant"])
        m = b["cumulant"]
        norm2 = np.sum(m * m)
        s = np.linalg.svd(m, compute_uv=False)
        a = whiten(b["gramL"])
        z = whiten(b["gramR"])
        # Back-transform into coefficients of the original pair basis.
        v = a @ leading(a @ m @ z)
        v /= np.linalg.norm(v)
        row = dict(
            holes=holes,
            tp=tp,
            U=u,
            buffer=gap,
            sigma1=s[0],
            optimal_share=s[0] ** 2 / norm2,
            left_d2=(D @ leading(m)) ** 2,
            whitened_left_d2=(v @ D) ** 2,
        )
        for name, w in [("fixed8", fixed), ("matched", matched), ("d", D)]:
            signed = w @ m @ w
            row[name + "_amplitude"] = signed
            row[name + "_share"] = signed**2 / norm2
            assert row[name + "_share"] <= row["optimal_share"] + 1e-10
        if gap == 2:
            e, q = np.linalg.eigh(m)
            row.update(
                max_signed=e[-1], min_signed=e[0], positive_d2=(q[:, -1] @ D) ** 2
            )
        else:
            row.update(max_signed=None, min_signed=None, positive_d2=None)
        rows.append(row)
    write_csv("transfer.csv", rows)
    return rows


def sensitivity(data):
    """End blocks related by reflection. Keep the sign in the common local frame."""
    rows = []
    masks = {
        "all": np.ones(len(D), dtype=bool),
        "intersite": np.array([i != j for i, j in PAIRS]),
        "bonds": D != 0,
    }
    for (length, holes, tp, u, gap), b in sorted(data.items()):
        if length != 6 or gap != 2 or not u:
            continue
        np.testing.assert_allclose(b["gramL"], b["gramR"], atol=1e-9)
        for name, mask in masks.items():
            idx = np.ix_(mask, mask)
            gram = b["gramL"][idx]
            for c in ("raw", "cumulant"):
                m = b[c][idx]
                for ratio in (None, 1e-4, 1e-3, 1e-2, 1e-1):
                    a = whiten(gram, ratio) if ratio else np.eye(len(m))
                    val, v = np.linalg.eigh(a @ ((m + m.T) / 2) @ a)
                    best = np.argmax(abs(val))
                    coeff = a @ v[:, best]
                    coeff /= np.linalg.norm(coeff)
                    rows.append(
                        dict(
                            holes=holes,
                            tp=tp,
                            U=u,
                            basis=name,
                            channel=c,
                            ridge=ratio if ratio else "unscaled",
                            signed_score=val[best],
                            d2=(D[mask] @ coeff) ** 2,
                            unscaled_amplitude=coeff @ m @ coeff,
                            local_weight=coeff @ gram @ coeff,
                        )
                    )
    write_csv("sensitivity.csv", rows)


def plot(data, rows):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, teal, red, blue, grey = "#162d45", "#007f74", "#ba4525", "#396ac5", "#637489"
    mpl.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "xtick.color": grey,
            "ytick.color": grey,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5df",
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )
    fig = plt.figure(figsize=(13.2, 8.2))
    fig.text(
        0.065,
        0.942,
        "Does a local pair filter survive a larger ladder?",
        size=23,
        weight="bold",
    )
    fig.text(
        0.065,
        0.9,
        "Open Hubbard ladders   /   two holes   /   end plaquettes   /   nearest-neighbour hopping t = 1",
        color=grey,
        size=12,
    )
    grid = fig.add_gridspec(
        2, 2, left=0.075, right=0.96, bottom=0.12, top=0.815, hspace=0.54, wspace=0.30
    )
    ax = fig.add_subplot(grid[0, 0])
    ax.set_title("A    Pair shape learned at U/t = 8", loc="left", pad=13)
    for offset, L in [(0, 4), (2.45, 6)]:
        vec = leading(data[L, 2, 0, 8, L - 4]["cumulant"])
        xy = np.array([[0, 1], [0, 0], [1.38, 1], [1.38, 0]]) + [offset, 0]
        for (i, j), value in zip(PAIRS, vec):
            if i == j:
                continue
            x, y = xy[[i, j]].T
            ax.plot(
                x,
                y,
                lw=abs(value) * 16,
                c=teal if value > 0 else red,
                solid_capstyle="round",
            )
            if abs(value) > 0.1:
                ax.text(
                    x.mean(),
                    y.mean(),
                    f"{value:+.2f}",
                    ha="center",
                    va="center",
                    bbox=dict(fc="white", ec="none", pad=1.8),
                    size=10,
                    weight="bold",
                )
        ax.scatter(*xy.T, c=ink, s=65, zorder=4)
        ax.text(
            offset + 0.69,
            -0.31,
            f"2 × {L}    |⟨d, u₁⟩|² = {(D @ vec) ** 2:.1%}",
            ha="center",
            size=10,
        )
    ax.set(xlim=(-0.42, 4.25), ylim=(-0.57, 1.16))
    ax.axis("off")

    def select(tp=0, holes=2):
        return [
            r
            for r in rows
            if r["tp"] == tp and r["holes"] == holes and r["buffer"] == 2
        ]

    def draw(ax, series, key, label, c, marker="o", ls="-"):
        ax.plot(
            [r["U"] for r in series],
            [r[key] for r in series],
            label=label,
            c=c,
            marker=marker,
            ls=ls,
            lw=2,
            ms=5,
        )

    def style(ax, percent=False):
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks([2, 4, 6, 8, 12])
        ax.set_xlabel("U / t")
        if percent:
            ax.set_ylim(0, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, fontsize=9, loc="best")

    ax = fig.add_subplot(grid[0, 1])
    ax.set_title("B    Signed correlations on 2 × 6", loc="left", pad=13)
    draw(ax, select(), "max_signed", "Most positive", teal)
    draw(ax, select(), "min_signed", "Most negative", red)
    draw(ax, select(), "d_amplitude", "Ideal d projection", ink, "x", "--")
    ax.axhline(0, color=grey, lw=0.8)
    style(ax)
    ax = fig.add_subplot(grid[1, 0])
    ax.set_title("C    Fraction of squared matrix norm captured", loc="left", pad=13)
    draw(ax, select(), "optimal_share", "Best rank one on 2 × 6", grey, "s", "--")
    draw(ax, select(), "matched_share", "2 × 4 filter, same U", teal)
    draw(ax, select(), "d_share", "Ideal d", red, "x", ":")
    style(ax, True)
    ax = fig.add_subplot(grid[1, 1])
    ax.set_title("D    Same filter under diagonal hopping", loc="left", pad=13)
    draw(ax, select(), "fixed8_share", "t′ = 0", teal)
    if select(-0.2):
        draw(ax, select(-0.2), "fixed8_share", "t′ = −0.2t", blue, "s")
    style(ax, True)
    fig.text(
        0.064,
        0.031,
        "Equal-time singlet cumulant after Wick subtraction. A shows intersite terms. D freezes the 2 × 4 filter at U/t = 8, t′ = 0.",
        color=grey,
        size=10,
    )
    fig.savefig(OUT / "pair_filters.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data = read()
    sensitivity(data)
    plot(data, assess(data))
