# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Exact quadratic reference in a particle-up / hole-down basis."""

import numpy as np
from pair_ladder import hopping
from phase_dmrg import cached
from response_run import profile


def exact(area, v, eta, phi, mu=None):
    h = hopping(12, 1.0) + np.diag(v * profile(area).ravel())
    if mu is None:
        levels = np.linalg.eigvalsh(h)
        mu = float(levels[9:11].mean())
    h = h - mu * np.eye(24)
    # Independent d form factor, + along legs, - along rungs.
    d = np.array(
        [[0, -1, 1, 0], [-1, 0, 0, 1], [1, 0, 0, -1], [0, 1, -1, 0]]
    ) / np.sqrt(8)
    p = np.zeros_like(h, dtype=complex)
    p[6:10, 6:10] = -eta * d
    p[14:18, 14:18] = -eta * np.exp(1j * phi) * d
    energies, u = np.linalg.eigh(np.block([[h, p], [p.conj().T, -h.T]]))
    proj = u[:, :24] @ u[:, :24].conj().T
    j = 4 * eta * (np.exp(1j * phi) * (proj[14:18, 38:42].conj() * d).sum()).imag
    return dict(
        mu=mu,
        j=float(j),
        E=float(energies[:24].sum() + np.trace(h)),
        N=float(2 * proj[:24, :24].trace().real),
        A=float((proj[6:10, 30:34].real * d).sum()),
        B=float((proj[14:18, 38:42].real * d).sum()),
    )


def spectrum(area, v, fraction=0.5):
    """Independent second-order perturbation theory, ordered up/down orbitals."""
    from phase_dmrg import BONDS

    e, r = np.linalg.eigh(hopping(12, 1.0) + np.diag(v * profile(area).ravel()))
    mu = (1 - fraction) * e[9] + fraction * e[10]
    e -= mu

    def form(x):
        return sum(
            s
            * (np.outer(r[x + i], r[x + j]) + np.outer(r[x + j], r[x + i]))
            / np.sqrt(8)
            for i, j, s in BONDS
        )

    cross = form(6) * form(14)
    row = dict(area=area, v=v, fraction=fraction, mu=mu)
    for label, k in [("minus", slice(0, 10)), ("plus", slice(10, 24))]:
        row["static_" + label] = cross[k, k].sum()
        row["K_" + label] = (cross[k, k] / np.abs(e[k, None] + e[None, k])).sum()
    row["K"] = row["K_plus"] + row["K_minus"]
    return row


if __name__ == "__main__":
    for sign in (1, -1):
        args = ("holdW", 0.15)
        ref = exact(*args, 0.12, 0 if sign == 1 else np.pi)
        est = cached(*args, 192, mu=round(ref["mu"], 7), eta=0.12, sign=sign, u=0.0)
        print(
            "exact",
            ref,
            "dmrg errors",
            {k: est[k] - value for k, value in ref.items() if k in est},
        )
        cached(*args, 384, mu=round(ref["mu"], 7), eta=0.12, sign=sign, u=0.0)
