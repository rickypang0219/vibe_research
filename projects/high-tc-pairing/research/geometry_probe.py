# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Independent mirror-even and mirror-odd pair fields. Sites and fields in hopping units."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from doping_analysis import lowest
from doping_run import PAIRS, D, mu_mid, potential, product
from scale_analysis import REV
from scale_probe import ScanModel
from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS

OUT = Path(__file__).with_name("geometry")


def shapes(r):
    m, p = lowest(12, 20, r)
    q = np.linalg.svd(m + p)[2][0]
    q *= np.sign(D @ q)
    basis = np.linalg.svd(m + p)[2][:2].T
    v = D - basis @ (basis.T @ D)
    return dict(d=D, pole=q, null=v / np.linalg.norm(v))


def path(r, name, sign, eta, chi):
    return OUT / "runs" / f"r{r}_{name}_{sign}_{eta}_{chi}.json"


def run(r, name, sign, eta, chi):
    dest = path(r, name, sign, eta, chi)
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    t = monotonic()
    x = (10 - r) // 2
    v = shapes(r)[name]
    src = eta / np.sqrt(2) * np.r_[v, np.zeros(10 * (r // 2 - 1)), sign * REV @ v]
    mu = mu_mid(12, 20)
    model = ScanModel(
        dict(
            lattice="Square",
            Lx=12,
            Ly=2,
            bc_x="open",
            bc_y="open",
            bc_MPS="finite",
            t=1.0,
            U=8.0,
            cons_N="parity",
            cons_Sz="Sz",
            mu=mu - potential(12),
            start=x,
            source=tuple(src),
        )
    )
    psi = MPS.from_product_state(
        model.lat.mps_sites(), product(12, 20), bc="finite", unit_cell_width=12
    )
    info = dmrg.run(
        psi,
        model,
        dict(
            max_trunc_err=0.005,
            mixer=True,
            mixer_params=dict(disable_after=4),
            chi_list={0: 32, 2: 64, 4: 128, 5: chi},
            trunc_params=dict(chi_max=chi, svd_min=1.0e-12),
            min_sweeps=8,
            max_sweeps=14,
            max_E_err=1.0e-9,
            max_S_err=1.0e-6,
        ),
    )
    psi.canonical_form()
    stats = info["sweep_statistics"]

    def read(z):
        return (
            np.array(
                [
                    sum(
                        psi.expectation_value_term(
                            [("Cdu", 2 * z + a), ("Cdd", 2 * z + b)]
                        )
                        for a, b in ((i, j), (j, i))
                    )
                    / np.sqrt(2 * (1 + (i == j)))
                    for i, j in PAIRS
                ]
            )
            / eta
        )

    left, right = read(x), REV @ read(x + r)
    response = (left + sign * right) / np.sqrt(2)
    record = dict(
        r=r,
        key=name,
        sign=sign,
        chi=chi,
        eta=eta,
        mu=mu,
        source=src.tolist(),
        v=v.tolist(),
        N=float(sum(psi.expectation_value("Ntot"))),
        energy=float(model.H_MPO.expectation_value(psi)),
        response=response.tolist(),
        scalar=v @ response,
        left=left.tolist(),
        right=right.tolist(),
        mirror=np.linalg.norm(left - sign * right)
        / np.linalg.norm(left + sign * right),
        discarded=float(stats["max_trunc_err"][-1]),
        last_change=float(abs(np.diff(stats["E"])[-1])),
        norm_error=float(np.linalg.norm(psi.norm_test())),
    )
    dest.write_text(json.dumps(record, indent=2) + "\n")
    print(
        dest.name,
        record["scalar"],
        record["mirror"],
        round(monotonic() - t),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("r", type=int, nargs="+", choices=(4, 6))
    p.add_argument("--key", choices=("d", "pole", "null"), required=True)
    p.add_argument("--sign", type=int, choices=(-1, 1), required=True)
    p.add_argument("--eta", type=float, default=0.04)
    p.add_argument("--chi", type=int, default=288)
    args = p.parse_args()
    for r in args.r:
        run(r, args.key, args.sign, args.eta, args.chi)
