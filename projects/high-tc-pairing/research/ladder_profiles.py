# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "matplotlib==3.11.2"]
# ///
"""Compare placements at equal block separation using saved correlation matrices."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).with_name("long_ladder")


def profiles():
    with (OUT / "windows.csv").open() as f:
        table = [
            {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(f)
            if int(r["buffer"]) == 2
        ]
    rows = []
    for path in sorted(OUT.glob("L*_chi*.npz")):
        with np.load(path) as z:
            length, chi = int(z["length"]), int(z["chi"])
            holes = 1 - z["density"].reshape(-1, 2).mean(axis=1)
        points = [r for r in table if r["length"] == length and r["chi"] == chi]
        assert len(points) == length - 5
        for r in points:
            i = int(r["x"])
            rows.append(
                dict(
                    length=length,
                    chi=chi,
                    x=i,
                    edge=int(r["edge"]),
                    hole_A=holes[i : i + 2].mean(),
                    hole_gap=holes[i + 2 : i + 4].mean(),
                    hole_B=holes[i + 4 : i + 6].mean(),
                    **{
                        k: r[k]
                        for k in (
                            "fixed",
                            "ideal_d",
                            "optimal",
                            "rank90",
                            "d_signed",
                            "raw_d",
                            "sigma1",
                            "spin_norm",
                            "single_norm",
                        )
                    },
                )
            )
    with (OUT / "profiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def draw(rows):
    ink, green, orange, blue, grey = (
        "#122d47",
        "#008375",
        "#c15025",
        "#3669b9",
        "#667989",
    )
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
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 9.4), height_ratios=[1.18, 1, 0.84])
    fig.subplots_adjust(
        top=0.812, bottom=0.117, left=0.092, right=0.965, wspace=0.20, hspace=0.28
    )
    fig.text(
        0.055,
        0.945,
        "Moving the same pair filter along a Hubbard ladder",
        size=21,
        weight="bold",
    )
    fig.text(
        0.056,
        0.905,
        "U/t = 8    •    1/6 hole doping    •    two 2 × 2 blocks separated by two rungs    •    open boundaries",
        color=grey,
    )
    for col, L in enumerate((12, 18)):
        cap = max(r["chi"] for r in rows if r["length"] == L)

        def series(key, chi=cap, length=L):
            return np.array(
                [r[key] for r in rows if r["length"] == length and r["chi"] == chi]
            )

        x = series("x")
        a, b, c = axes[:, col]
        a.set_title(f"2 × {L}    /    χ = {cap}", loc="left", weight="bold", pad=12)
        for panel in (a, b, c):
            panel.grid(axis="y", alpha=0.23)
            panel.set_xticks(x)
            panel.axvline((L - 6) / 2, ls=":", lw=1.3, c=grey)
            if panel != c:
                panel.tick_params(labelbottom=False)
        a.plot(
            x, series("optimal"), "s--", color=grey, lw=1.5, ms=4, label="Best rank one"
        )
        a.plot(
            x,
            series("fixed"),
            "o-",
            color=green,
            lw=2.3,
            ms=5,
            label="Frozen 2 × 4 filter",
        )
        a.plot(x, series("ideal_d"), "x:", color=orange, lw=1.5, label="Ideal d")
        a.set_ylim(0, 1.04)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        if col == 0:
            a.legend(loc="lower left", frameon=False, fontsize=9)
            a.set_ylabel("Squared norm retained")
            b.set_ylabel("Signed d projection")
            c.set_ylabel("Holes per site")
        b.plot(
            x, series("d_signed", 256), "o--", color=grey, ms=4, lw=1.3, label="χ = 256"
        )
        b.plot(x, series("d_signed"), "o-", color=blue, ms=4, lw=2, label=f"χ = {cap}")
        b.set_ylim(0, 0.0165)
        if col == 0:
            b.legend(frameon=False, fontsize=9, loc="upper center")
        c.plot(
            x,
            series("hole_gap"),
            "o-",
            color=orange,
            label="Between blocks",
            lw=2,
            ms=4,
        )
        c.plot(
            x,
            (series("hole_A") + series("hole_B")) / 2,
            "s--",
            color=grey,
            label="Inside blocks",
            ms=4,
        )
        c.set_ylim(0.075, 0.25)
        c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        c.set_xlabel("First rung of left block (zero-based)")
    fig.text(
        0.058,
        0.033,
        "Bottom row: hole density between blocks (orange) and inside them (grey). Vertical dotted line marks the centered position.",
        color=grey,
        fontsize=10,
    )
    fig.savefig(OUT / "profiles.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw(profiles())
