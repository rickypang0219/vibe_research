# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5","scipy==1.18.1","matplotlib==3.11.2"]
# ///
"""Square-cluster, ladder and LSCO comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark_score import OUT, read

navy, blue, teal, red, gold = "#152b44", "#3a69aa", "#008275", "#c94e30", "#ae7308"


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.edgecolor": "#c6d1db",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(
        hspace=0.59, wspace=0.25, left=0.09, right=0.965, top=0.835, bottom=0.10
    )
    fig.text(
        0.045,
        0.943,
        "Which features of pairing survive compression?",
        size=22,
        weight="bold",
    )
    fig.text(
        0.045,
        0.907,
        "A–C   Open 4 × 4 projected t–J model, two holes, J/t = 0.30  "
        "    •      D   Hubbard ladder proxies and LSCO films",
        size=11,
        color="#49627b",
    )
    a, b, c, d = axs.flat
    for ax, title in zip(
        axs.flat,
        [
            "A    Strongest static pair response",
            "B    Symmetry changes with imaginary time",
            "C    Forecast error grows with time",
            "D    Film transition vs. ladder proxies",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", size=13, pad=12, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4ebf2")
    a.axis("off")
    a.set_aspect("equal", adjustable="box", anchor="W")
    a.set_xlim(-0.6, 6.6)
    a.set_ylim(-0.4, 3.45)
    f = np.load(OUT / "square_full.npz")["vectors"][:, -1].copy()
    f *= np.sign(f[0])
    for w, (i, j) in zip(f, np.load(OUT / "square.npz")["bonds"], strict=True):
        a.plot(
            [i % 4, j % 4],
            [i // 4, j // 4],
            color=teal if w > 0 else red,
            linewidth=38 * abs(w),
            solid_capstyle="round",
        )
    ids = np.arange(16)
    a.scatter(ids % 4, ids // 4, 70, color=navy, zorder=3, edgecolors="white")
    a.text(3.7, 2.6, "+   Horizontal", color=teal, weight="bold")
    a.text(3.7, 2.05, "−   Vertical", color=red, weight="bold")
    a.text(3.7, 1.15, "Line width shows\nbond amplitude.", size=10)
    a.text(3.7, 0.25, "90° rotation\nflips the sign.", size=10)
    z = read(OUT / "time.csv")
    z = z[z["tau"] <= 0.1]
    t = z["tau"]
    for k, col, name in [("A1", red, "A₁  (s)"), ("B1", teal, "B₁  (d)")]:
        b.plot(t, z[k], label=name, color=col, lw=2.5)
    t0 = t[np.argmin(abs(z["A1"] - z["B1"]))]
    b.axvline(t0, ls=":", color=navy)
    b.text(t0 + 0.003, 0.61, f"{t0:.3f}", size=10)
    b.set(
        xlabel=r"Imaginary time  $t\tau$  ($\hbar=1$)",
        ylabel="Top eigenvalue in sector",
        xlim=(0, 0.1),
    )
    b.legend(frameon=False, loc="upper right")
    z = read(OUT / "forecast.csv")
    for k, col in [(1, red), (2, blue), (3, teal)]:
        w = z[(z["source"] == "low") & (z["depth"] == k)]
        c.plot(
            w["tau"],
            w["relative_C_error"] * 100,
            "o-",
            lw=2,
            color=col,
            label=f"{k} state" + ("s" if k > 1 else ""),
        )
    c.set(
        xlabel=r"Forecast time  $t\tau$   (last input 0.625)",
        ylabel="Relative error in C (%)",
        xticks=[1, 2, 4],
        yscale="log",
        ylim=(0.12, 160),
        yticks=[0.2, 1, 5, 20, 100],
        yticklabels=["0.2", "1", "5", "20", "100"],
    )
    c.legend(loc="lower right", frameon=False, fontsize=10)
    z = read(OUT / "dome.csv")
    for k, col, name in [
        ("current", red, "Driven current"),
        ("alignment", blue, "Alignment"),
        ("d_weight", teal, "d weight"),
        ("film", navy, "LSCO films"),
    ]:
        d.plot(
            z["x"],
            z[k],
            "-o" if k == "film" else "--",
            lw=2.6 if k == "film" else 1.9,
            color=col,
            label=name,
        )
    d.set(
        xlabel="Sr fraction x  (ladder p ≈ x)",
        ylabel="Fraction of five-point peak",
        ylim=(0, 1.09),
        xticks=z["x"],
    )
    d.legend(frameon=False, loc="lower left", fontsize=9)
    fig.text(
        0.09,
        0.018,
        "Panel D uses resistive inflection temperatures from "
        "arXiv:cond-mat/0305021, Table I. Model curves compare shape only.",
        size=9,
        color="#49627b",
    )
    fig.savefig(OUT / "checks.png", dpi=180)


if __name__ == "__main__":
    main()
