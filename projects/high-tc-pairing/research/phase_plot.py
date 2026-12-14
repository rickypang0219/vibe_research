# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Replot saved endpoint contrasts, with no tensor-network dependencies."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).with_name("phase")
navy, teal, red, grey, sky = "#152f49", "#067a73", "#bb4928", "#627589", "#d6e0e8"


def plot():
    with (OUT / "contrasts.csv").open() as fp:
        data = {
            (r["area"], r["metric"], float(r["eta"]), int(r["chi"])): tuple(
                float(r[k]) for k in ("minus", "plus", "pct")
            )
            for r in csv.DictReader(fp)
        }
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.titlecolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": sky,
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig = plt.figure(figsize=(12.6, 7.2))
    fig.text(
        0.065,
        0.917,
        "Does static pair overlap predict the current?",
        size=23,
        weight="bold",
    )
    fig.text(
        0.067,
        0.859,
        "Two local potentials, swept from −0.15t to +0.15t    /    2 × 12 Hubbard ladder    /    external d-like pair sources",
        size=12,
        color=grey,
    )
    a = fig.add_axes([0.086, 0.22, 0.352, 0.5])
    b = fig.add_axes([0.64, 0.22, 0.309, 0.5])
    a.set_title(
        "A    Static overlap vs induced current", loc="left", pad=20, weight="bold"
    )
    b.set_title("B    Change across each sweep", loc="left", pad=20, weight="bold")
    groups = [("holdW", teal, "Nearly fixed W"), ("holdQ", red, "Nearly fixed Q")]
    for label, c, name in groups:
        x = [1e3 * z for z in data[label, "Q", 0, 768][:2]]
        y = [1e3 * z for z in data[label, "current", 0.12, 256][:2]]
        a.annotate(
            "",
            (x[1], y[1]),
            (x[0], y[0]),
            arrowprops=dict(
                arrowstyle="-|>", color=c, lw=2, mutation_scale=18, shrinkA=6, shrinkB=6
            ),
        )
        a.scatter(
            x, y, s=67, facecolors=["white", c], edgecolor=c, lw=2, zorder=5, label=name
        )
    a.text(
        10.49,
        1.66,
        "Nearly fixed W",
        color=teal,
        weight="bold",
        ha="center",
        rotation=27,
    )
    a.text(
        8.98,
        1.82,
        "Nearly fixed Q",
        color=red,
        weight="bold",
        ha="center",
        va="center",
        rotation=86,
    )
    a.set_xlim(7.45, 11.92)
    a.set_ylim(1.04, 2.32)
    a.grid(color=sky, alpha=0.5)
    a.set_xlabel("Zero-source overlap Q  (× 10⁻³)")
    a.set_ylabel("Particle current at π/2  (× 10⁻³ t/ℏ)")
    rows = [
        ("W", 0, 768, "Local weight W"),
        ("Q", 0, 768, "Static overlap Q"),
        ("current", 0.12, 256, "Current, U = 8t"),
        ("K", 0.12, 384, "Energy response, U = 8t"),
        ("current_free", 0.12, 0, "Current, U = 0"),
    ]
    b.axvline(0, color=grey, lw=0.8)
    for i, (metric, amp, chi, lab) in enumerate(rows):
        for j, (label, c, name) in enumerate(groups):
            pct = data[label, metric, amp, chi][2]
            y = 4 - i + 0.155 * (1 - 2 * j)
            b.barh(y, pct, height=0.24, color=c)
            b.text(
                pct + (3 if pct >= 0 else -3),
                y,
                f"{pct:+.1f}%" if abs(pct) > 0.1 else f"{pct:+.2f}%",
                ha="left" if pct >= 0 else "right",
                va="center",
                size=9,
                color=c,
            )
    b.set_xlim(-91, 130)
    b.set_xticks([-50, 0, 50, 100])
    b.xaxis.set_major_formatter(PercentFormatter(100))
    b.set_yticks(range(4, -1, -1), [x[-1] for x in rows])
    b.tick_params(axis="y", length=0, pad=6)
    b.spines["left"].set_visible(False)
    b.set_xlabel("Relative to the negative endpoint")
    fig.text(
        0.067,
        0.074,
        "Open markers indicate the negative endpoint. Current and energy use source strength 0.12t. The U = 0 reference is exact.",
        color=grey,
        size=10,
    )
    fig.text(
        0.067,
        0.036,
        "The response is induced by external fields. It does not establish spontaneous order, zero resistance or a transition temperature.",
        color=grey,
        size=10,
    )
    fig.savefig(OUT / "phase.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
