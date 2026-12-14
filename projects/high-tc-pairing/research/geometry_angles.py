# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","matplotlib==3.11.2"]
# ///
"""Interaction scan and controls."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("geometry")


def read(prefix, u):
    with (OUT / f"{prefix}_U{u}.csv").open() as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def draw():
    colors = ["#00796e", "#c05231", "#586fa1"]
    ink = "#192f46"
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
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.15))
    fig.subplots_adjust(left=0.073, right=0.965, top=0.714, bottom=0.20, wspace=0.27)
    fig.text(
        0.02,
        0.917,
        "Do pair addition and removal select the same local shape?",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.021,
        0.842,
        "Open 2 × 6 Hubbard ladder    /    0° = same direction up to sign    /    90° = orthogonal",
        fontsize=11,
    )
    cfg = [("angle", [0, 1, 2, 4, 6, 8]), ("uniform", [0, 4, 8]), ("N8", [0, 2, 4, 8])]
    rows = []
    for p, us in cfg + [("N4", cfg[0][1])]:
        for u in us:
            data = read(p, u)
            rows.append(
                dict(
                    case=p,
                    U=u,
                    N=int(data[0]["N"]),
                    mean_angle=np.mean([r["angle"] for r in data]),
                    mean_bond=np.mean([r["bond_angle"] for r in data]),
                    mean_rank1=np.mean([r["rank1"] for r in data]),
                    edge=data[0]["angle"],
                    inner=data[1]["angle"],
                    middle=data[2]["angle"],
                )
            )
    with (OUT / "interaction.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for j, ax in enumerate(axes):
        ax.set_title(
            ["A    Ten electrons, by block position", "B    Mean over all five blocks"][
                j
            ],
            loc="left",
            fontsize=12.5,
            weight="bold",
            pad=14,
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe4e8")
        ax.set(
            xticks=range(0, 9, 2),
            yticks=[0, 15, 30, 45, 60, 75, 90],
            xlim=(-0.2, 8.85),
            ylim=(0, 96),
            xlabel="Interaction U/t",
        )
        ax.set_yticklabels([f"{v}°" for v in range(0, 91, 15)])
        ax.tick_params(length=0, pad=5)
    for j, (p, us) in enumerate(cfg):
        x = cfg[0][1]
        y = [read("angle", u)[j]["angle"] for u in x]
        axes[0].plot(
            x,
            y,
            color=colors[j],
            lw=2,
            marker=["o", "s", "^"][j],
            label=["Outer", "Inner", "Center"][j],
        )
        q = [r["mean_angle"] for r in rows if r["case"] == p]
        axes[1].plot(
            us,
            q,
            color=colors[j],
            lw=2,
            ls=["-", "--", ":"][j],
            marker=["o", "s", "^"][j],
            label=["10, W+", "10, uniform", "8, W+"][j],
        )
    axes[1].plot(
        cfg[0][1],
        [r["mean_angle"] for r in rows if r["case"] == "N4"],
        color="#8c637c",
        lw=1.8,
        ls="-.",
        marker="D",
        label="4, W+",
    )
    for ax in axes:
        ax.legend(frameon=False, loc="upper right", ncols=1, fontsize=9)
    fig.text(
        0.02,
        0.033,
        "Each angle compares two ground-state transition vectors in the same ten singlet channels. Lines connect sampled interactions.",
        fontsize=10,
    )
    fig.savefig(OUT / "angles.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
