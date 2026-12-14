# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1", "numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Ground states at 1/6 hole doping. Run before ladder_correlations.py."""

from pathlib import Path
from time import monotonic

import numpy as np
from tenpy.algorithms import dmrg
from tenpy.models.hubbard import FermiHubbardModel
from tenpy.networks.mps import MPS

CACHE = Path(__file__).resolve().parents[1] / "tmp" / "ladder_mps"


def run(length, chi, *, mu=0.0, output=None, shift=0):
    t0 = monotonic()
    model = FermiHubbardModel(
        dict(
            lattice="Square",
            Lx=length,
            Ly=2,
            bc_y="open",
            bc_x="open",
            bc_MPS="finite",
            mu=mu,
            U=8.0,
            t=1.0,
            cons_N="N",
            cons_Sz="Sz",
        )
    )
    assert np.array_equal(
        model.lat.order[:, :2], [(x, y) for x in range(length) for y in (0, 1)]
    )
    sites = model.lat.mps_sites()
    assert length % 6 == 0
    # Alternate spins among occupied orbitals for an exactly balanced initial state.
    occupied = iter(["up", "down"] * (5 * length // 6))
    state = [
        "empty" if (x - shift) % 6 == 2 + y else next(occupied)
        for x in range(length)
        for y in (0, 1)
    ]
    psi = MPS.from_product_state(sites, state, bc="finite", unit_cell_width=length)
    info = dmrg.run(
        psi,
        model,
        dict(
            max_trunc_err=0.003,
            mixer=True,
            mixer_params=dict(disable_after=5),
            chi_list={0: 32, 2: 64, 4: min(128, chi), 6: chi},
            trunc_params=dict(chi_max=chi, svd_min=1.0e-12),
            max_E_err=1.0e-9,
            max_S_err=1.0e-6,
            min_sweeps=9,
            max_sweeps=12,
        ),
    )
    psi.canonical_form()
    energy = model.H_MPO.expectation_value(psi)
    stats = info["sweep_statistics"]
    out = dict(
        energy=energy,
        chi=max(psi.chi),
        length=length,
        sweeps=stats["sweep"],
        sweep_energy=stats["E"],
        discarded=stats["max_trunc_err"],
        density=psi.expectation_value("Ntot"),
        sz=psi.expectation_value("Sz"),
    )
    order = [sites[0].state_index(s) for s in ("empty", "up", "down", "full")]
    for j in range(2 * length):
        out[f"B{j}"] = (
            psi.get_B(j, form="B").transpose(["p", "vL", "vR"]).to_ndarray()[order]
        )
        out[f"S{j}"] = psi.get_SL(j)
    path = output if output is not None else CACHE / f"L{length}_chi{chi}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mu=mu, shift=shift, **out)
    print(
        length,
        chi,
        energy,
        stats["max_trunc_err"][-1],
        round(monotonic() - t0, 1),
        flush=True,
    )


if __name__ == "__main__":
    for case in [
        (6, 256),
        (6, 768),
        (12, 256),
        (12, 512),
        (12, 768),
        (18, 256),
        (18, 512),
    ]:
        run(*case)
