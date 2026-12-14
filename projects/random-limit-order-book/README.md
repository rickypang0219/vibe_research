# Emergent price formation and predictive information in a random limit order book

**PANG KA CHUN** · Preprint v3 · December 2026

[Read the paper](output/pdf/AAA.pdf) · [廣東話研究導讀](PRB-001.md) · [LaTeX source](AAA.tex) · [Derivations](derivations.tex)

The experiment studies price formation under independent random submissions and deterministic matching. It compares fixed two-lot orders with equiprobable one- and three-lot orders, using 48 paired paths of 20,000 submissions each. The paper derives the one-step price-direction law, examines the role of absolute queue depth, and tests how order-flow history changes the response to a new order.

## Reproduce

Run from this directory with Python 3.14 and uv. Tectonic is required to compile the paper.

```sh
uv sync --frozen --python 3.14
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pyrefly check
uv run --frozen python -m unittest -v
uv run --frozen python simulate.py
uv run --frozen python analyze.py
uv run --frozen python figures.py
tectonic -o output/pdf AAA.tex
```

The published CSV summaries are in `output/`. Event-level Parquet files are regenerated into `tmp/paths/`. Python assertions must remain enabled. The paper's numerical prose must be updated when experimental parameters change.

The model uses a fixed absolute price grid, no cancellations, and synthetic orders. It does not establish profitability, a critical point, or a universal scaling law.
