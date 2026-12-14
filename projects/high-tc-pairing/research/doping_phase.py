# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Independent current at pi/2 between two external d-like fields at separation four."""

import argparse
import json

from doping_run import AREA, OUT, V, mu_mid
from phase_dmrg import solve


def run(n):
    path = OUT / f"current_N{n}.json"
    if path.exists():
        return
    r = solve(AREA, V, 256, n=n, mu=mu_mid(12, n), eta=0.12, sign=0)
    path.write_text(json.dumps(r, indent=2) + "\n")
    print(n, r["j_cut"], r["N"], r["last_change"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="+", choices=(18, 20, 22))
    for n in p.parse_args().n:
        run(n)
