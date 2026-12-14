# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","matplotlib==3.11.2"]
# ///
"""Real-space weights, prediction errors and measured source gains."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).with_name("courier")


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def draw():
    ink = "#162f43"
    teal = "#027e75"
    coral = "#c35035"
    grey = "#7691a6"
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
    fig, ax = plt.subplots(
        1, 3, figsize=(14, 5.25), gridspec_kw={"width_ratios": [1.13, 1, 1.02]}
    )
    fig.subplots_adjust(left=0.087, right=0.978, top=0.72, bottom=0.215, wspace=0.55)
    fig.text(
        0.018,
        0.926,
        "A local pair shape survives a change of potential",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.019,
        0.862,
        "Open 2 × 12 Hubbard ladder   /   20 electrons at zero source   /   U/t = 8   /   zero-frequency cross response",
        fontsize=11,
    )
    for a, title in zip(
        ax, ["A    Bond weights", "B    Prediction error", "C    Direct source test"]
    ):
        a.set_title(title, loc="left", fontsize=13, weight="bold", pad=15, color=ink)
        a.spines[:].set_visible(False)
        a.grid(axis="x", color="#e1e7eb", lw=0.9)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=5)
    a = ax[0]
    z = np.load(OUT / "holdW_+0.15.npz")
    idx = [1, 8, 2, 3, 0, 7]
    d = np.array([-0.5, -0.5, 0.5, 0, 0, 0])
    w = z["vectors"][idx, 0]
    ev, evec = np.linalg.eigh(z["free"])
    free = evec[idx, np.argmax(abs(ev))]
    if free @ d < 0:
        free = -free
    y = np.arange(6)
    a.axvline(0, c=ink, lw=0.85)
    for off, r, c, name in [
        (-0.19, w, teal, "Response"),
        (0, d, grey, "Ideal d"),
        (0.19, free, coral, "Free"),
    ]:
        a.barh(y + off, r, height=0.17, color=c, label=name)
    a.set(
        yticks=y,
        yticklabels=[
            "Outer rung",
            "Inner rung",
            "Leg",
            "Diagonal",
            "Outer site",
            "Inner site",
        ],
        xlim=(-0.8, 0.6),
        xticks=[-0.6, -0.3, 0, 0.3, 0.6],
        ylim=(5.6, -0.6),
    )
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.125),
        frameon=False,
        ncol=3,
        fontsize=9,
        handlelength=1,
        columnspacing=1,
    )
    a = ax[1]
    err = {r["model"]: float(r["relative_error"]) * 100 for r in read("pooled.csv")}
    keys = ["free1", "d1", "static1", "cumulant1", "dynamic1", "full"]
    y = np.arange(6)
    values = [err[k] for k in keys]
    a.barh(y, values, height=0.57, color=[coral, grey, grey, grey, teal, ink])
    for i, v in enumerate(values):
        a.text(v + 2, i, f"{v:.1f}%", va="center", fontsize=9.5)
    a.set(
        yticks=y,
        yticklabels=[
            "Free",
            "Ideal d",
            "Equal time",
            "Cumulant",
            "Response",
            "Full matrix",
        ],
        xlim=(0, 118),
        xticks=[0, 25, 50, 75, 100],
        ylim=(5.6, -0.6),
    )
    a.set_xlabel("Pooled relative error (%)", labelpad=10)
    a = ax[2]
    data = read("transfer.csv")
    y = np.arange(4)
    for off, key, c, name in [
        (-0.12, "ratio", teal, "Matched"),
        (0.12, "fixed_d", coral, "Fixed d"),
    ]:
        x = [100 * (float(r[key]) - 1) for r in data if r["probe"] == "swap"]
        a.barh(y + off, x, height=0.22, color=c, label=name)
        for i, v in enumerate(x):
            a.text(v + 1, i + off, f"+{v:.1f}%", va="center", fontsize=9)
    a.set(
        yticks=y,
        yticklabels=["W −", "W +", "Q −", "Q +"],
        xlim=(0, 62),
        xticks=[0, 15, 30, 45, 60],
        ylim=(3.53, -0.53),
    )
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.125),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    fig.text(
        0.019,
        0.035,
        "A   One coefficient per bond or site at W +.     B   16 mixed probes, rank one except full matrix.     C   Gain over d → d using the opposite endpoint’s source.",
        fontsize=10,
    )
    fig.savefig(OUT / "courier.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()
