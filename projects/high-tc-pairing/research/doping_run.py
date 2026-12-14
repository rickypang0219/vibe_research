# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Centered W+ potential. Fixed-number energies and parity-conserving pair probes."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from courier_probe import transfer_vector
from pair_ladder import PAIRS, D
from phase_dmrg import init
from response_run import profile
from scale_probe import AREA, ScanModel, V
from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS

OUT = Path(__file__).with_name("doping")
F = transfer_vector(AREA, V, "swap")
CACHE = OUT.parents[1] / "tmp" / "doping_mps"


def state_file(L, n, chi):
    return CACHE / f"L{L}_N{n}_chi{chi}.npz"


def potential(L):
    assert L >= 12 and L % 2 == 0
    return V * np.pad(profile(AREA), (((L - 12) // 2,) * 2, (0, 0)))


def product(L, n):
    if L == 12 and n in [18, 20, 22]:
        return init(n)
    h = 2 * L - n
    holes = set(((np.arange(h) + 0.5) * (2 * L) / h).astype(int)) if h else set()
    spins = iter(["up", "down"] * L)
    return ["empty" if i in holes else next(spins) for i in range(2 * L)]


def file(L, n, chi, key="E", r=0, eta=0.0):
    return OUT / "runs" / f"L{L}_N{n}_{key}_r{r}_chi{chi}_eta{eta:g}.json"


def load(L, n, chi, key="E", r=0, eta=0.0):
    row = json.loads(file(L, n, chi, key, r, eta).read_text())
    assert (row["L"], row["n"], row["chi"], row["key"], row["r"], row["eta"]) == (
        L,
        n,
        chi,
        key,
        r,
        eta,
    )
    return row


def mu_mid(L, n):
    return (load(L, n + 2, 256)["energy"] - load(L, n - 2, 256)["energy"]) / 4


def run(L, n, chi, key="E", r=0, eta=0.0):
    dest = file(L, n, chi, key, r, eta)
    keep = key == "E" and n % 2 == 0 and chi == 384
    if dest.exists() and (not keep or state_file(L, n, chi).exists()):
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    t = monotonic()
    if key == "E":
        assert r == 0 and eta == 0
        x, mu, src = 0, 0.0, np.zeros(10)
    else:
        assert n % 2 == 0 and r % 2 == 0 and 2 <= r <= L - 2 and eta > 0
        x = (L - 2 - r) // 2
        mu = mu_mid(L, n)
        src = eta * dict(d=D, F=F)[key]
    model = ScanModel(
        dict(
            lattice="Square",
            Lx=L,
            Ly=2,
            bc_x="open",
            bc_y="open",
            bc_MPS="finite",
            t=1.0,
            U=8.0,
            cons_N="parity" if eta else "N",
            cons_Sz="Sz",
            mu=mu - potential(L),
            start=x,
            source=tuple(src),
        )
    )
    psi = MPS.from_product_state(
        model.lat.mps_sites(), product(L, n), bc="finite", unit_cell_width=L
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
            max_sweeps=14 if L > 12 else 12,
            max_E_err=1.0e-9,
            max_S_err=1.0e-6,
        ),
    )
    psi.canonical_form()
    if keep:
        CACHE.mkdir(parents=True, exist_ok=True)
        site = model.lat.mps_sites()[0]
        order = [site.state_index(s) for s in ("empty", "up", "down", "full")]
        tensors = {
            f"B{j}": psi.get_B(j, form="B")
            .transpose(["p", "vL", "vR"])
            .to_ndarray()[order]
            for j in range(2 * L)
        }
        np.savez_compressed(state_file(L, n, chi), **tensors)
    stats = info["sweep_statistics"]
    dens = np.array(psi.expectation_value("Ntot"))

    def field(z):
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

    y = np.stack([field(z) for z in range(L - 1)]) if eta else np.empty((0, 10))
    rec = dict(
        L=L,
        n=n,
        chi=chi,
        eta=eta,
        r=r,
        key=key,
        start=x,
        mu=mu,
        source=src.tolist(),
        energy=float(model.H_MPO.expectation_value(psi)),
        N=float(dens.sum()),
        density=dens.tolist(),
        Sz=float(sum(psi.expectation_value("Sz"))),
        response=y.tolist(),
        sweeps=int(stats["sweep"][-1]) if "sweep" in stats else len(stats["E"]),
        discarded=float(stats["max_trunc_err"][-1]),
        last_change=float(abs(np.diff(stats["E"])[-1])),
        norm_error=float(np.linalg.norm(psi.norm_test())),
    )
    dest.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        dest.name,
        "E",
        rec["energy"],
        "N",
        rec["N"],
        "deltaE",
        rec["last_change"],
        "time",
        round(monotonic() - t),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("L", type=int)
    p.add_argument("n", type=int, nargs="+")
    p.add_argument("--chi", type=int, default=256)
    p.add_argument("--keys", nargs="+", choices=["E", "d", "F"], default=["E"])
    p.add_argument("--r", nargs="+", type=int, default=[0])
    p.add_argument("--eta", type=float, default=0.0)
    args = p.parse_args()
    for n in args.n:
        for r in args.r:
            for k in args.keys:
                run(args.L, n, args.chi, k, r, args.eta)
