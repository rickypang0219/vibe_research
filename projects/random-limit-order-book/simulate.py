"""Generate paired paths. Store the pre-order quote and the realized response."""

import logging
from itertools import groupby
from pathlib import Path
from random import Random
from typing import Literal, NamedTuple

import polars as pl

from order_book import Book, Fill, Order, Quote, read_quote, submit_order

K = 101
STEPS = 20_000
TRAIN = 16
PATHS = 48
OUT = Path("output")
DATA = Path("tmp/paths")
SEED = 20261213
logger = logging.getLogger(__name__)


class Event(NamedTuple):
    bid: int | None
    ask: int | None
    db: int | None
    da: int | None
    eligible: bool
    move: int | None
    traded: int
    net: int
    allocation_changed: bool


def get_mid2(quote: Quote) -> int | None:
    if quote.bid is None or quote.ask is None:
        return None
    return quote.bid.price_tick + quote.ask.price_tick


def group_fills(fills: tuple[Fill, ...]) -> list[tuple[int, int]]:
    return [
        (tick, sum(f.quantity for f in rows))
        for tick, rows in groupby(fills, key=lambda f: f.price_tick)
    ]


def replay_order(fifo: Book, lifo: Book, order: Order) -> tuple[int, bool]:
    left = submit_order(fifo, order)
    right = submit_order(lifo, order, lifo=True)
    assert isinstance(left, tuple) and isinstance(right, tuple)
    if left == right:
        return sum(f.quantity for f in left), False
    assert group_fills(left) == group_fills(right)
    return sum(f.quantity for f in left), sorted(left) != sorted(right)


def simulate_path(path: int, *, random_size: bool) -> pl.DataFrame:
    rng = Random(SEED + path)
    fifo, lifo = Book({}, {}), Book({}, {})
    bv = av = net = 0
    events: list[Event] = []
    pre = read_quote(fifo)
    for i in range(STEPS):
        side: Literal[1, -1] = 1 if rng.getrandbits(1) else -1
        tick = rng.randint(1, K)
        draw = 1 + 2 * rng.getrandbits(1)
        qty = draw if random_size else 2
        traded, changed = replay_order(fifo, lifo, Order(i, side, tick, qty))
        post = read_quote(fifo)
        assert post == read_quote(lifo)
        assert not (
            post.bid and post.ask and post.bid.price_tick >= post.ask.price_tick
        )
        before, after = get_mid2(pre), get_mid2(post)
        move = None if before is None or after is None else after - before
        eligible = min(bv, av) > 3
        assert not eligible or move is not None
        net += side * qty
        bv += (qty if side == 1 else 0) - traded
        av += (qty if side == -1 else 0) - traded
        assert min(bv, av) >= 0 and bv - av == net
        events.append(
            Event(
                pre.bid.price_tick if pre.bid else None,
                pre.ask.price_tick if pre.ask else None,
                pre.bid.depth if pre.bid else None,
                pre.ask.depth if pre.ask else None,
                eligible,
                move,
                traded,
                net,
                changed,
            )
        )
        pre = post
    for prices, expected in ((fifo.bids, bv), (fifo.asks, av)):
        assert sum(o.remaining for q in prices.values() for o in q) == expected
    return pl.DataFrame(events, orient="row", infer_schema_length=None).with_row_index(
        "event", offset=1
    )


def run_simulation() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for path in range(PATHS):
        for mode in ("fixed", "random"):
            frame = simulate_path(path, random_size=mode == "random")
            frame.write_parquet(DATA / f"{mode}-{path}.parquet", use_pyarrow=True)
        if (path + 1) % 8 == 0:
            logger.info("Completed %d paired paths", path + 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_simulation()
