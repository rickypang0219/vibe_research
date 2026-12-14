# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","matplotlib==3.11.2"]
# ///
"""Summary of distance, source generalization and the block merge."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("scale")


def table(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def draw():
    ink = "#192f46"
    teal = "#05786d"
    red = "#bd5033"
    grey = "#8194ad"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.08]}
    )
    fig.subplots_adjust(left=0.055, right=0.976, top=0.713, bottom=0.23, wspace=0.39)
    fig.text(
        0.018,
        0.915,
        "One strong channel, but its shape depends on location",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.019,
        0.851,
        "Open 2 × 12 Hubbard ladder   /   W + potential   /   Mirror-related blocks   /   Zero-frequency pair response",
        fontsize=11,
    )
    for a, title in zip(
        axes,
        [
            "A    Leading share after normalization",
            "B    Fixed filter vs d source",
            "C    Combining two blocks per side",
        ],
    ):
        a.set_title(title, loc="left", fontsize=12, weight="bold", pad=16, color=ink)
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dfe6eb", lw=0.9)
        a.tick_params(length=0, pad=6)
    ax = axes[0]
    for interaction, color, marker in [("8", teal, "o"), ("0", grey, "s")]:
        rows = sorted(
            [
                r
                for r in table("distances.csv")
                if r["centered"] == "1" and r["U"] == interaction
            ],
            key=lambda r: int(r["r"]),
        )
        x = [int(r["r"]) for r in rows]
        y = [100 * float(r["rank1"]) for r in rows]
        ax.plot(x, y, c=color, label=f"U/t = {interaction}", marker=marker, lw=2, ms=7)
    ax.set(
        ylim=(0, 105),
        yticks=[0, 25, 50, 75, 100],
        xticks=x,
        xlim=(1.5, 8.5),
        xlabel="Separation in rungs",
    )
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.legend(loc="lower center", ncols=2, frameon=False)
    ax = axes[1]
    y = [100 * (float(r["fixed_norm"]) - 1) for r in table("direct.csv")]
    ax.bar(x, y, width=1.12, color=[teal if v > 0 else red for v in y])
    ax.axhline(0, c=ink, lw=0.85)
    for i, v in zip(x, y):
        ax.text(
            i,
            v + (1.3 if v > 0 else -1.3),
            f"{v:+.1f}%",
            ha="center",
            va="bottom" if v > 0 else "top",
            weight="bold",
        )
    ax.set(
        ylim=(-12, 26), yticks=[-10, 0, 10, 20], xticks=x, xlabel="Separation in rungs"
    )
    ax.set_yticklabels(["−10%", "0", "+10%", "+20%"])
    ax = axes[2]
    rows = {r["key"]: r for r in table("merge.csv")}
    order = ["odd", "d_even", "even", "learned", "best"]
    y = [float(rows[k]["direct"]) for k in order]
    ax.bar(range(5), y, color=[red, grey, teal, teal, ink], width=0.66)
    ax.axhline(0, c=ink, lw=0.85)
    for i, v in enumerate(y):
        ax.text(
            i,
            max(0, v) + 0.009,
            f"{v:.3f}" if abs(v) > 0.001 else "≈ 0",
            ha="center",
            fontsize=10,
        )
    ax.set(
        xticks=range(5),
        xticklabels=["F − F", "d + d", "F + F", "Tuned\nF", "Full\nopt."],
        yticks=[0, 0.1, 0.2, 0.3],
        ylim=(-0.006, 0.32),
    )
    fig.text(
        0.019,
        0.083,
        "A   Fraction of squared singular values.     B   Fixed d detector, normalized by the local response.     C   Direct matched response divided by local response.",
        fontsize=10,
    )
    fig.text(
        0.019,
        0.032,
        "F is frozen from W −.   The near-zero difference-channel readout in C still leaves a signal in the sum channel.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(OUT / "scale.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
