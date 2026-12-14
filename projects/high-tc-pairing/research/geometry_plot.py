# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","matplotlib==3.11.2"]
# ///
"""Projective angles and parity-resolved response."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).with_name("geometry")


def read(n):
    with (OUT / n).open() as f:
        return list(csv.DictReader(f))


def draw():
    ink = "#192f46"
    teal = "#037971"
    red = "#bc5237"
    grey = "#8098aa"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "ytick.color": ink,
            "xtick.color": ink,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(14.6, 5.45), gridspec_kw={"width_ratios": [1, 1.04, 1.14]}
    )
    fig.subplots_adjust(left=0.057, right=0.978, wspace=0.4, top=0.72, bottom=0.21)
    fig.text(
        0.017,
        0.922,
        "Low-energy states locate the pair channel but miss part of its response",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.018,
        0.85,
        "Open Hubbard ladders     /     U = 8t     /     1 in 6 sites hole-doped on average     /     Mirror-symmetric potential",
        fontsize=11,
    )
    for a, title in zip(
        axes,
        [
            "A    Angle between local shapes",
            "B    Peak response retained",
            "C    Cumulative d-like response",
        ],
    ):
        a.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=15)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=5)
        a.set_axisbelow(True)
    ax = axes[0]
    vec = np.array(
        [
            [float(v) for k, v in row.items() if k.startswith("p")]
            for row in read("atlas.csv")
            if row["n"] == "20" and 1 <= int(row["start"]) <= 9
        ]
    )
    theta = np.degrees(np.arccos(np.clip(abs(vec @ vec.T), 0, 1)))
    cmap = LinearSegmentedColormap.from_list(
        "shapes", ["#eff7f6", "#96cec8", "#007a73", "#15394f"]
    )
    ax.imshow(theta, cmap=cmap, vmin=0, vmax=theta.max())
    for i in range(9):
        for j in range(9):
            ax.text(
                j,
                i,
                f"{theta[i, j]:.0f}°",
                va="center",
                ha="center",
                fontsize=8,
                color=ink if theta[i, j] < theta.max() * 0.54 else "white",
            )
    ax.set(
        xticks=range(9),
        yticks=range(9),
        xticklabels=range(1, 10),
        yticklabels=range(1, 10),
        xlabel="Block start",
        ylabel="Block start",
    )
    ax = axes[1]
    data = read("links.csv")
    keys = ["fixed_d", "fixed_F", "pooled", "local", "in_plane"]
    for j, key in enumerate(keys):
        v = 100 * np.array([float(row[key]) for row in data])
        c = teal if j == 3 else ink if j == 4 else grey
        ax.plot([min(v), max(v)], [j, j], c=c, lw=2.2)
        ax.scatter(v, np.full(len(v), j), s=24, c=c, alpha=0.45)
        ax.scatter([v.mean()], [j], s=67, c=c, marker="D", edgecolors="white", zorder=5)
        ax.text(101, j, f"{v.mean():.1f}%", va="center", weight="bold", color=c)
    ax.grid(axis="x", color="#e2e9eb")
    ax.set(
        yticks=range(5),
        yticklabels=["Ideal d", "Frozen F", "Shared", "Local", "Local plane"],
        xticks=[75, 80, 85, 90, 95, 100],
        xlim=(71, 108),
        ylim=(4.6, -0.6),
        xlabel="Fraction of largest singular value (%)",
    )
    ax = axes[2]
    q = read("quadrature.csv")
    e = np.array([float(r["cost"]) for r in q])
    w = np.array([float(r["cross"]) for r in q])
    order = np.argsort(e)
    xs = np.r_[0, e[order]]
    ys = np.r_[0, np.cumsum(w[order])]
    ax.grid(axis="y", color="#e2e9eb")
    ax.step(xs, ys, where="post", color=teal, lw=2.4)
    ax.axhline(w.sum(), color=ink, lw=1.2, ls="--")
    ax.text(
        3.94, w.sum() - 0.009, f"Full   {w.sum():.3f}", va="top", ha="right", color=ink
    )
    ax.text(0.59, 0.257, "Lowest states   0.245", color=teal, weight="bold")
    ax.annotate(
        "First odd contribution",
        xy=(1.074, 0.184),
        xytext=(1.33, 0.066),
        color=red,
        arrowprops=dict(arrowstyle="->", color=red),
    )
    ax.set(
        xlim=(0, 4),
        ylim=(-0.006, 0.295),
        xticks=range(5),
        xlabel="Excitation cost cutoff / t",
        ylabel="Cross response × t",
    )
    fig.text(
        0.018,
        0.069,
        "A–B   2 × 12, N = 20.   Each dot is a block pair, diamonds show means. The plane uses two local directions and optimizes their mixing for each pair.",
        fontsize=10,
    )
    fig.text(
        0.018,
        0.025,
        "C   2 × 6, N = 10.   Signed Lanczos quadrature for even and odd mirror combinations. The dashed line includes all energies.",
        fontsize=10,
    )
    fig.savefig(OUT / "geometry.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
