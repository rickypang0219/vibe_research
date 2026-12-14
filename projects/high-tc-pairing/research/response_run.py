# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1", "numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Fixed-N 2x12 ladder. Positive v raises the local electron energy."""

import argparse

import numpy as np
from ladder_dmrg import CACHE, run

DEST = CACHE.parent / "response"
REGIONS = dict(gap=[5, 6], blocks=[3, 4, 7, 8], outside=[2, 9])

# Fixed before evaluating the +/-0.15 tests, from the +/-0.20 chi=512 slopes.
MIX = {"holdW": (1.0, 0.14927), "holdQ": (-1.0386, 1.0)}


def profile(area):
    if area in MIX:
        a, b = MIX[area]
        return a * profile("gap") + b * profile("blocks")
    w = np.zeros((12, 2))
    w[REGIONS[area], :] = 2 / len(REGIONS[area])
    assert w.sum() == 4
    return w


def sweep(area, chi, amplitude, shift):
    for v in (-amplitude, amplitude) if amplitude else (0.0,):
        path = DEST / f"{area}_{v:+.3f}_{chi}_{shift}.npz"
        if not path.exists():
            print(path.name, flush=True)
            run(12, chi, mu=-v * profile(area), output=path, shift=shift)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("area", choices=[*REGIONS, *MIX])
    p.add_argument("chi", type=int)
    p.add_argument("amplitude", type=float)
    p.add_argument("--shift", type=int, default=0)
    args = p.parse_args()
    sweep(**vars(args))
