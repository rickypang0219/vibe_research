# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Ten-channel response to one weak, real pairing field on the left block."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from pair_ladder import PAIRS, D
from phase_dmrg import center, init
from response_run import profile
from tenpy.algorithms import dmrg
from tenpy.models.hubbard import FermiHubbardModel
from tenpy.networks.mps import MPS

OUT = Path(__file__).with_name("courier")
FLIP = np.array([PAIRS.index(tuple(sorted((i ^ 1, j ^ 1)))) for i, j in PAIRS])
INDICES = [i for i, j in enumerate(FLIP) if i <= j]
CASES = [(a, v) for a in ("holdW", "holdQ") for v in (-0.15, 0.15)]
# Predefined mixed probes include both transverse parities.
PROBES = dict(d=D, extended_s=abs(D))
for k, row in enumerate(
    np.linalg.qr(np.random.default_rng(10617).standard_normal((10, 10)))[0].T
):
    PROBES[f"test{k}"] = row


class LocalModel(FermiHubbardModel):
    def init_terms(self, params):
        super().init_terms(params)
        for (i, j), weight in zip(PAIRS, params.get("source", None)):
            if weight == 0:
                continue
            for a, b in [(i, j), (j, i)]:
                self.add_local_term(
                    -weight / np.sqrt(2 * (1 + (i == j))),
                    [("Cdu", (3 + a // 2, a % 2, 0)), ("Cdd", (3 + b // 2, b % 2, 0))],
                    plus_hc=True,
                )


def transfer_vector(area, v, key):
    with np.load(OUT / f"{area}_{-v:+.2f}.npz") as z:
        vec = z["vectors"][:, 0].copy()
    if key == "no_diagonal":
        vec[[3, 5]] = 0
    return vec / np.linalg.norm(vec)


def run(area, v, key, eta, chi):
    folder = OUT / ("transfer" if key in ("swap", "no_diagonal") else "runs")
    folder.mkdir(exist_ok=True, parents=True)
    if key in {"d", "no_diagonal", "swap"} and chi == 384 and eta == 0.03:
        folder = OUT / "sensitivity"
        folder.mkdir(exist_ok=True)
    path = folder / f"{area}_{v:+.2f}_{key}_{eta}_{chi}.json"
    if path.exists():
        return
    t = monotonic()
    if key in ("swap", "no_diagonal"):
        vec = transfer_vector(area, v, key)
    else:
        vec = np.eye(10)[int(key)] if key.isdigit() else PROBES[key]
    mu = center(area, v)
    model = LocalModel(
        dict(
            lattice="Square",
            Lx=12,
            Ly=2,
            bc_y="open",
            bc_x="open",
            bc_MPS="finite",
            t=1.0,
            U=8.0,
            cons_N="parity",
            cons_Sz="Sz",
            mu=mu - v * profile(area),
            source=tuple(eta * vec),
        )
    )
    psi = MPS.from_product_state(
        model.lat.mps_sites(), init(20), bc="finite", unit_cell_width=12
    )
    info = dmrg.run(
        psi,
        model,
        dict(
            max_trunc_err=0.005,
            mixer=True,
            mixer_params=dict(disable_after=4),
            chi_list={0: 32, 2: 64, 4: min(128, chi), 5: chi},
            trunc_params=dict(chi_max=chi, svd_min=1e-12),
            min_sweeps=8,
            max_sweeps=12,
            max_E_err=1e-9,
            max_S_err=1e-6,
        ),
    )
    psi.canonical_form()
    stats = info["sweep_statistics"]

    def pair(i, j):
        return float(
            sum(
                psi.expectation_value_term(
                    [("Cdu", 14 + (a ^ 2)), ("Cdd", 14 + (b ^ 2))]
                )
                for a, b in ((i, j), (j, i))
            )
            / np.sqrt(2 * (1 + (i == j)))
        )

    y = np.array([pair(i, j) for i, j in PAIRS]) / eta
    record = dict(
        area=area,
        v=v,
        mu=mu,
        key=key,
        chi=chi,
        eta=eta,
        source=vec.tolist(),
        response=y.tolist(),
        N=float(sum(psi.expectation_value("Ntot"))),
        energy=float(model.H_MPO.expectation_value(psi)),
        discarded=float(stats["max_trunc_err"][-1]),
        last_change=float(abs(np.diff(stats["E"])[-1])),
    )
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(
        path.name,
        "norm",
        np.linalg.norm(y),
        "d",
        D @ y,
        "time",
        round(monotonic() - t),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", type=int, choices=range(4))
    p.add_argument("--keys", nargs="+", default=[str(k) for k in INDICES])
    p.add_argument("--chi", type=int, default=224)
    p.add_argument("--eta", type=float, default=0.06)
    args = p.parse_args()
    for key in args.keys:
        run(*CASES[args.case], key, args.eta, args.chi)
