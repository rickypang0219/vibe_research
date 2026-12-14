# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1", "numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Phase-sensitive pair fields, open Hubbard ladder. All energies in hopping units."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from response_run import profile
from tenpy.algorithms import dmrg
from tenpy.models.hubbard import FermiHubbardModel
from tenpy.networks.mps import MPS

OUT = Path(__file__).with_name("phase")
BONDS = ((0, 2, 1), (1, 3, 1), (0, 1, -1), (2, 3, -1))


class PairModel(FermiHubbardModel):
    def init_terms(self, params):
        super().init_terms(params)
        for x, field in zip(
            params.get("starts", (3, 7)), params.get("fields", (0.0, 0.0))
        ):
            if not field:
                continue
            for i, j, s in BONDS:
                for a, b in ((i, j), (j, i)):
                    self.add_local_term(
                        -s * field / np.sqrt(8),
                        [
                            ("Cdu", (x + a // 2, a % 2, 0)),
                            ("Cdd", (x + b // 2, b % 2, 0)),
                        ],
                        plus_hc=True,
                    )


def init(n):
    holes = {18: [3, 6, 10, 13, 17, 20], 20: [4, 7, 16, 19], 22: [5, 18]}[n]
    spins = iter(["up", "down"] * (n // 2))
    return ["empty" if i in holes else next(spins) for i in range(24)]


def solve(area, v, chi, n=20, mu=0.0, eta=0.0, sign=1, u=8.0):
    t = monotonic()
    phase = 1j if sign == 0 else sign
    m = PairModel(
        dict(
            lattice="Square",
            Lx=12,
            Ly=2,
            bc_y="open",
            bc_x="open",
            bc_MPS="finite",
            t=1.0,
            U=u,
            cons_N="parity" if eta else "N",
            cons_Sz="Sz",
            mu=mu - v * profile(area),
            fields=(eta, eta * phase),
        )
    )
    psi = MPS.from_product_state(
        m.lat.mps_sites(), init(n), bc="finite", unit_cell_width=12
    )
    info = dmrg.run(
        psi,
        m,
        dict(
            max_trunc_err=0.005,
            mixer=True,
            mixer_params=dict(disable_after=4),
            chi_list={0: 32, 2: 64, 4: min(128, chi), 5: chi},
            trunc_params=dict(chi_max=chi, svd_min=1e-12),
            min_sweeps=8,
            max_sweeps=12,
            max_E_err=1.0e-9,
            max_S_err=1.0e-6,
        ),
    )
    psi.canonical_form()
    energy = float(m.H_MPO.expectation_value(psi))
    stats = info["sweep_statistics"]
    dens = psi.expectation_value("Ntot")

    def order(x):
        return sum(
            s * psi.expectation_value_term([("Cdu", 2 * x + a), ("Cdd", 2 * x + b)])
            for i, j, s in BONDS
            for a, b in ((i, j), (j, i))
        ) / np.sqrt(8)

    a = order(3) if eta else 0.0
    b = order(7) if eta else 0.0

    def current(x):
        return float(
            2
            * sum(
                psi.expectation_value_term([(cr, 2 * x + y), (ann, 2 * x + 2 + y)]).imag
                for cr, ann in [("Cdu", "Cu"), ("Cdd", "Cd")]
                for y in (0, 1)
            )
        )

    return dict(
        area=area,
        v=v,
        chi=chi,
        n=n,
        mu=mu,
        eta=eta,
        sign=sign,
        U=u,
        E=energy,
        N=float(sum(dens)),
        A=float(a.real),
        B=float(b.real),
        Ai=float(a.imag),
        Bi=float(b.imag),
        j_source_B=float(4 * eta * (phase * b).imag),
        j_source_A=float(-4 * eta * a.imag),
        j_cut=current(5),
        j_left=current(4),
        j_right=current(6),
        mirror=float(max(abs(dens - dens[::-1]))),
        discarded=float(stats["max_trunc_err"][-1]),
        last_change=float(abs(np.diff(stats["E"])[-1])),
        seconds=round(monotonic() - t, 1),
    )


def cached(area, v, chi, **kw):
    dest = OUT / "runs"
    dest.mkdir(exist_ok=True, parents=True)
    name = f"{area}_{v:+.2f}_{chi}_" + "_".join(
        f"{k}{val}" for k, val in sorted(kw.items())
    )
    path = dest / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    r = solve(area, v, chi, **kw)
    path.write_text(json.dumps(r, indent=2) + "\n")
    print(name, r, flush=True)
    return r


def center(area, v):
    sides = [cached(area, v, 192, n=n) for n in (18, 22)]
    return round((sides[1]["E"] - sides[0]["E"]) / 4, 7)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=["holdW", "holdQ"])
    p.add_argument("v", type=float)
    p.add_argument("--chi", type=int, default=192)
    p.add_argument("--eta", type=float, nargs="*", default=[])
    p.add_argument("--current", action="store_true")
    args = p.parse_args()
    mid = center(args.area, args.v)
    for amp in args.eta:
        for sense in [0] if args.current else [1, -1]:
            cached(args.area, args.v, args.chi, mu=mid, eta=amp, sign=sense)
