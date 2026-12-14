# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1","matplotlib==3.11.2"]
# ///
"""Derive finite-source pair response from energy differences and current across a cut."""

import csv
import json

import numpy as np
from phase_dmrg import OUT
from phase_free import exact, spectrum


def save(name, rows):
    if rows:
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def calculate():
    runs = [
        json.loads(file.read_text()) for file in sorted((OUT / "runs").glob("*.json"))
    ]
    cases = {
        (r["area"], r["v"], r["chi"], r["eta"], r["U"], r["sign"]): r
        for r in runs
        if r["eta"]
    }
    with (OUT.parent / "response/measurements.csv").open() as f:
        static = {
            (r["area"], float(r["v"])): r
            for r in csv.DictReader(f)
            if r["chi"] == "768" and r["area"].startswith("hold")
        }
    results = []
    for (area, v, chi, eta, u, sign), r in sorted(cases.items()):
        if sign != 1 or (area, v, chi, eta, u, -1) not in cases:
            continue
        p = cases[area, v, chi, eta, u, -1]
        assert p["mu"] == r["mu"]
        delta = p["E"] - r["E"]
        # Independent estimate from the source-strength derivative, equal only to leading order.
        amp = (r["A"] + r["B"] - p["A"] + p["B"]) / (4 * eta)
        results.append(
            dict(
                area=area,
                v=v,
                U=u,
                chi=chi,
                eta=eta,
                mu=r["mu"],
                E0=r["E"],
                Epi=p["E"],
                delta=delta,
                K=delta / (4 * eta**2),
                K_derivative=amp,
                N0=r["N"],
                Npi=p["N"],
                max_last_change=max(p["last_change"], r["last_change"]),
                max_discarded=max(p["discarded"], r["discarded"]),
            )
        )
    save("energies.csv", results)
    direct = []
    for r in runs:
        if r["sign"] != 0:
            continue
        vals = [
            r[k] for k in ("j_left", "j_cut", "j_right", "j_source_A", "j_source_B")
        ]
        direct.append(
            dict(
                area=r["area"],
                v=r["v"],
                chi=r["chi"],
                eta=r["eta"],
                N=r["N"],
                U=r["U"],
                K_cut=r["j_cut"] / (4 * r["eta"] ** 2),
                spread=np.ptp(vals) / abs(r["j_cut"]),
                **{k: r[k] for k in r if k.startswith("j_")},
            )
        )
    save("current.csv", direct)
    save("spectrum.csv", [spectrum(area, v) for area, v in sorted(static)])
    save(
        "detuning.csv",
        [spectrum(area, v, f) for area, v in sorted(static) for f in (0.25, 0.5, 0.75)],
    )
    free = []
    for area, v in sorted(static):
        for eta in (0.001, 0.06, 0.12):

            def energy(phi):
                return exact(area, v, eta, phi)["E"]

            delta = energy(np.pi) - energy(0.0)
            j = exact(area, v, eta, np.pi / 2)["j"]
            free.append(
                dict(area=area, v=v, eta=eta, delta=delta, K=delta / (4 * eta**2), j=j)
            )
    save("quadratic.csv", free)
    contrasts = []
    for area in ("holdW", "holdQ"):

        def add(metric, lo, hi, chi=0, eta=0.0, area=area):
            contrasts.append(
                dict(
                    area=area,
                    metric=metric,
                    chi=chi,
                    eta=eta,
                    minus=lo,
                    plus=hi,
                    pct=100 * (hi / lo - 1),
                )
            )

        for k in ("W", "Q", "M", "C"):
            add(k, float(static[area, -0.15][k]), float(static[area, 0.15][k]), 768)
        for metric, table, key in [
            ("K", results, "K"),
            ("K_derivative", results, "K_derivative"),
            ("current", direct, "j_cut"),
            ("K_free", free, "K"),
        ]:
            values = {
                (r.get("chi", 0), r["eta"], r["v"]): r[key]
                for r in table
                if r["area"] == area and r.get("U", 8) == 8
            }
            for (chi, eta, v), lo in values.items():
                if v < 0 and (chi, eta, -v) in values:
                    add(metric, lo, values[chi, eta, -v], chi, eta)
        current = {
            r["v"]: r["j"] for r in free if r["area"] == area and r["eta"] == 0.12
        }
        add("current_free", current[-0.15], current[0.15], 0, 0.12)
    save("contrasts.csv", contrasts)
    return contrasts


if __name__ == "__main__":
    calculate()
