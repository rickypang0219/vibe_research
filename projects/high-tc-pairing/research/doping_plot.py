# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","matplotlib==3.11.2"]
# ///
"""Finite-size and low-energy diagnostics. Run after doping_analysis.py."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).with_name("doping")


def read(name):
    with (OUT / name).open() as f:
        return [
            {k: (float(v) if v else None) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def draw():
    navy = "#1b3650"
    green = "#00786b"
    orange = "#c1502f"
    blue = "#607faa"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.labelcolor": navy,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.25))
    fig.subplots_adjust(left=0.06, right=0.984, wspace=0.32, top=0.72, bottom=0.24)
    fig.text(
        0.018,
        0.913,
        "A change in ladder length reverses the source preference",
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.019,
        0.844,
        "Open Hubbard ladders    /    U/t = 8    /    Fixed W+ potential in the central six rungs    /    Zero temperature",
        fontsize=11,
    )
    for a, title in zip(
        axes,
        [
            "A    Fixed filter vs d at six rungs",
            "B    Two-hole binding on 12 rungs",
            "C    Two-state reconstruction",
        ],
    ):
        a.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=15)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dee6ed", linewidth=0.9)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=5)
    ax = axes[0]
    data = read("sensitivity.csv")
    x = np.arange(2)
    for j, chi in enumerate((288, 384)):
        y = np.array([100 * r["gain"] for r in data if r["chi"] == chi])
        pos = x + (j - 0.5) * 0.33
        ax.bar(
            pos,
            y,
            0.29,
            color=[blue, green][j],
            label=["χ 288, η/t 0.04", "χ 384, η/t 0.03"][j],
        )
        for i, v in zip(pos, y):
            ax.text(
                i,
                v + (0.6 if v > 0 else -0.6),
                f"{v:+.1f}%",
                va="bottom" if v > 0 else "top",
                ha="center",
                fontsize=9,
            )
    ax.axhline(0, color=navy, lw=0.9)
    ax.set(
        ylim=(-12, 15),
        xticks=x,
        xticklabels=["12 rungs", "18 rungs"],
        yticks=[-10, -5, 0, 5, 10, 15],
    )
    ax.set_yticklabels(["−10%", "−5%", "0", "5%", "10%", "15%"])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax = axes[1]
    y = [r["pair_binding384"] for r in read("binding.csv") if r["L"] == 12]
    ax.bar(range(3), y, 0.56, color=[green if v >= 0 else orange for v in y])
    ax.axhline(0, color=navy, lw=0.9)
    for i, v in enumerate(y):
        ax.text(
            i,
            v + (0.006 if v > 0 else -0.006),
            f"{v:+.3f} t",
            va="bottom" if v > 0 else "top",
            ha="center",
        )
    ax.set(
        xticks=range(3),
        xticklabels=["8.3%", "16.7%", "25.0%"],
        ylim=(-0.048, 0.162),
        xlabel="Hole fraction in the final state",
        yticks=[0, 0.05, 0.1, 0.15],
    )
    ax = axes[2]
    rows = read("full.csv")
    x = np.arange(4)
    for j, key in enumerate(["mode_overlap", "relative_error"]):
        y = [100 * r[key] for r in rows]
        pos = x + (j - 0.5) * 0.37
        ax.bar(
            pos,
            y,
            0.34,
            color=[green, orange][j],
            label=["Mode overlap²", "Matrix error"][j],
        )
        for i, v in zip(pos, y):
            ax.text(i, v + 2, f"{v:.1f}", va="bottom", ha="center", fontsize=8.5)
    ax.set(
        xticks=x,
        xticklabels=["2", "4", "6", "8"],
        yticks=[0, 25, 50, 75, 100],
        ylim=(0, 130),
        xlabel="Separation in rungs",
    )
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.legend(loc="upper center", frameon=False, fontsize=9, ncols=2)
    fig.text(
        0.02,
        0.071,
        "A   Normalized response with a fixed d detector at 1/6 hole doping.     B   Positive values favor a pair.     C   Full 10 × 10 response at L = 12, N = 20.",
        fontsize=10,
    )
    fig.text(
        0.02,
        0.023,
        "The two-state estimate keeps the lowest state in each of the N − 2 and N + 2 sectors. A high mode overlap can coexist with a large amplitude error.",
        fontsize=10,
    )
    fig.savefig(OUT / "doping.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
