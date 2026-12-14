# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Independent 4-rung fields, including the even and odd combination of frozen filters."""

import argparse

import numpy as np
from scale_analysis import REV, D, F, get, group, measured, metric, write
from scale_probe import run
from scipy.linalg import block_diag

KEYS = ["even", "odd", "learned", "best", "d_even"]


def vector(key, k=None):
    if key in ["even", "odd", "d_even"]:
        f = D if key == "d_even" else F
        return np.r_[f, (-1 if key == "odd" else 1) * f] / np.sqrt(2)
    if k is None:
        _, k = measured()
    a, b, c = group(k, [1, 3], [9, 7])
    q = block_diag(F[:, None], F[:, None]) if key == "learned" else np.eye(20)
    _, x, _ = metric(q.T @ a @ q, q.T @ b @ q, q.T @ c @ q)
    u = q @ x
    return u * np.sign(u[10:] @ D) / np.linalg.norm(u)


def verify(k):
    a, b, c = group(k, [1, 3], [9, 7])
    rows = []
    for key in KEYS:
        r = get(1, key, 0.04, 288)
        u = vector(key, k)
        np.testing.assert_allclose(r["source"], u, atol=1e-9)
        y = np.array(r["response"])
        local = np.r_[y[1], y[3]]
        out = np.r_[REV @ y[9], REV @ y[7]]
        rows.append(
            dict(
                key=key,
                outer_norm=np.linalg.norm(u[:10]),
                predicted=(u @ c @ u) / (u @ a @ u),
                direct=(u @ out) / (u @ local),
                raw=u @ out,
                local=u @ local,
                even_read=vector("even") @ out,
                odd_read=vector("odd") @ out,
                even_local=vector("even") @ local,
                odd_local=vector("odd") @ local,
                output_norm=np.linalg.norm(out),
                vector_error=np.linalg.norm(out - c @ u) / np.linalg.norm(out),
            )
        )
    write("merge.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=KEYS + ["verify"])
    for key in p.parse_args().keys:
        if key == "verify":
            verify(measured()[1])
        else:
            run(1, key, 0.04, 288, custom=vector(key))
