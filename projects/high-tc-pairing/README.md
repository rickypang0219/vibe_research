# High-Tc pairing and emergent geometry

**Working research notes · 14 December 2026 · Nine numerical studies**

Can a small set of pair operators retain the low-energy response of an interacting electron system? These studies use finite Hubbard ladders and a projected square-lattice t–J cluster. The notes are in Cantonese, with Python scripts, figures and machine-readable results.

**[Start with the benchmark report](research/BENCHMARKS.md)** · [Response channels](research/benchmarks/channels.csv) · [Two-hole binding](research/benchmarks/exchange.csv) · [Film comparison](research/benchmarks/dome.csv)

![Pair response on a 4 by 4 square, imaginary-time evolution, forecast errors and LSCO comparison](research/benchmarks/checks.png)

## What survived the checks

- On the open 4×4 square with two holes and J/t = 0.30, the leading static susceptibility mode changes sign under a quarter turn. A direction learned from the lowest pair-addition and removal transitions retains 99.59% of the maximum response when evaluated with the full susceptibility. Keeping only those two intermediate states captures 75.88% along that direction.
- The same d-wave symmetry of the 16-to-14 electron transition occurs on both sides of a sign change in the finite-cluster binding indicator. Symmetry alone cannot diagnose binding.
- The ladder d-wave weight misses the overdoped decline in the [LSCO film measurements, Table I](https://arxiv.org/pdf/cond-mat/0305021#page=25). Its mean absolute shape error is 14.41 percentage points after peak normalization. This comparison makes no prediction in kelvin.

The calculations use finite systems at zero temperature. Spontaneous superconductivity, thermodynamic phase stiffness, a full quantum-state RG transformation and a material transition temperature remain open questions.

## Research log

| Round | Question | Notes and results |
|---|---|---|
| 01 | How far can a local pair filter transfer? | [Plaquette and short ladder](research/ladder/README.md) |
| 02 | Does a fixed filter survive changes in length? | [Long ladders](research/long_ladder/README.md) |
| 03 | Can local pair weight and cross-region response vary separately? | [Response](research/response/README.md) |
| 04 | Does static overlap predict driven particle current? | [Phase probes](research/phase/README.md) |
| 05 | Does the same direction transfer to new potentials? | [Courier modes](research/courier/README.md) |
| 06 | What changes with distance and blocking? | [Scale](research/scale/README.md) |
| 07 | How do binding and response vary with hole density? | [Doping](research/doping/README.md) |
| 08 | Do pair addition and removal select the same local direction? | [Geometry](research/geometry/README.md) |
| 09 | Which proposals survive symmetry and experimental checks? | [Benchmarks and counterexamples](research/BENCHMARKS.md) |

## Reproduce the snapshot

From this project directory, use Python 3.12 or later and uv. The snapshot was tested with Python 3.14.8. The tests use the included numerical results and do not require the original MPS caches.

```sh
uv run --no-project --with-requirements requirements.txt python -m unittest discover -s research
```

Regenerate the benchmark tables and plot from the saved matrices and prior-round measurements with the following commands. They overwrite the corresponding generated files.

```sh
uv run --script research/benchmark_score.py
uv run --script research/benchmark_plot.py
```

The individual reports describe the full numerical runs. For round 9, change into the research directory before running the full sequence in the report. Large intermediate state vectors, temporary files and local environments are excluded. The archived arrays and tables support independent checks of the reported observables.
