# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""One real source, read out every two-rung plaquette, in physical site order."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from courier_probe import INDICES, transfer_vector
from pair_ladder import PAIRS, D
from phase_dmrg import center, init
from response_run import profile
from tenpy.algorithms import dmrg
from tenpy.models.hubbard import FermiHubbardModel
from tenpy.networks.mps import MPS

OUT = Path(__file__).with_name("scale")
AREA, V = "holdW", 0.15


class ScanModel(FermiHubbardModel):
    def init_terms(self, params):
        super().init_terms(params)
        start = params.get("start", 3)
        for index, weight in enumerate(params.get("source", None)):
            x = start + 2 * (index // 10)
            i, j = PAIRS[index % 10]
            if weight == 0:
                continue
            for a, b in ((i, j), (j, i)):
                self.add_local_term(
                    -weight / np.sqrt(2 * (1 + (i == j))),
                    [("Cdu", (x + a // 2, a % 2, 0)), ("Cdd", (x + b // 2, b % 2, 0))],
                    plus_hc=True,
                )


def run(start, key, eta, chi, custom=None):
    folder = OUT / "runs"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"x{start}_{key}_{eta}_{chi}.json"
    if path.exists():
        return
    t = monotonic()
    if custom is not None:
        vec = custom
        assert len(vec) == 20 and start == 1 and np.isclose(vec @ vec, 1)
    elif key.isdigit():
        vec = np.eye(10)[int(key)]
    elif key == "d":
        vec = D
    elif key == "swap":
        vec = transfer_vector(AREA, V, key)
    else:
        raise ValueError(key)
    mu = center(AREA, V)
    model = ScanModel(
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
            mu=mu - V * profile(AREA),
            start=start,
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

    def pair(x, i, j):
        return float(
            sum(
                psi.expectation_value_term([("Cdu", 2 * x + a), ("Cdd", 2 * x + b)])
                for a, b in ((i, j), (j, i))
            )
            / np.sqrt(2 * (1 + (i == j)))
        )

    y = np.array([[pair(x, i, j) for i, j in PAIRS] for x in range(11)]) / eta
    record = dict(
        start=start,
        area=AREA,
        v=V,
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
        norm_error=float(np.linalg.norm(psi.norm_test())),
    )
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(
        path.name, "d", np.round(y @ D, 5), "time", round(monotonic() - t), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int, choices=range(6))
    p.add_argument("--keys", nargs="+", default=[str(i) for i in INDICES])
    p.add_argument("--chi", type=int, default=224)
    p.add_argument("--eta", type=float, default=0.06)
    args = p.parse_args()
    for key in args.keys:
        run(args.start, key, args.eta, args.chi)
