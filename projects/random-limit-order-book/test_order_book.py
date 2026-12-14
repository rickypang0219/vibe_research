from collections import Counter, deque
from itertools import product
from random import Random
from unittest import TestCase

import polars as pl

from analyze import compute_kernel
from order_book import (
    Book,
    Fill,
    Level,
    Order,
    Quote,
    RestingOrder,
    read_quote,
    submit_order,
)
from simulate import get_mid2, replay_order


def make_book(db: int, da: int, ask: int = 101) -> Book:
    return Book(
        {99: deque([RestingOrder(0, 4)]), 100: deque([RestingOrder(1, db)])},
        {ask: deque([RestingOrder(2, da)]), 104: deque([RestingOrder(3, 4)])},
    )


def enumerate_moves(db: int, da: int, ask: int, high: int) -> Counter[int]:
    moves: Counter[int] = Counter()
    for buy, p, q in product((False, True), range(99, high + 1), (1, 3)):
        book = make_book(db, da, ask)
        book.asks[high] = book.asks.pop(104)
        fills = submit_order(book, Order(4, 1 if buy else -1, p, q))
        assert isinstance(fills, tuple)
        expected = min(
            q,
            sum(
                size
                for price, size in (
                    ((ask, da), (high, 4)) if buy else ((100, db), (99, 4))
                )
                if (price <= p if buy else price >= p)
            ),
        )
        assert sum(f.quantity for f in fills) == expected
        total = sum(
            o.remaining
            for prices in (book.bids, book.asks)
            for queue in prices.values()
            for o in queue
        )
        assert total == 8 + db + da + q - 2 * expected
        mid = get_mid2(read_quote(book))
        assert mid is not None
        moves[mid - 100 - ask] += 1
    return moves


class TestBook(TestCase):
    def test_toy_states(self) -> None:
        self.assertEqual(enumerate_moves(4, 2, 101, 102), {0: 14, 1: 1, 2: 1})
        self.assertEqual(enumerate_moves(2, 4, 101, 102), {0: 14, -1: 1, -2: 1})
        self.assertEqual(enumerate_moves(8, 4, 101, 102), {0: 16})

    def test_formula_including_spread_improvements(self) -> None:
        for db, da, ask in product(range(1, 5), range(1, 5), (101, 102, 103)):
            moves = enumerate_moves(db, da, ask, 104)
            frame = pl.DataFrame(
                {"bid": [2], "ask": [ask - 98], "db": [db], "da": [da]}
            )
            result = compute_kernel(frame, "random", 6)
            up = sum(n for v, n in moves.items() if v > 0)
            down = sum(n for v, n in moves.items() if v < 0)
            self.assertAlmostEqual(result["up"][0], up / 24)
            self.assertAlmostEqual(result["down"][0], down / 24)

    def test_partial_fill_stays_first_and_price_limit_binds(self) -> None:
        book = make_book(2, 3)
        submit_order(book, Order(4, -1, 101, 1))
        snapshot = read_quote(book)
        self.assertEqual(submit_order(book, Order(5, 1, 101, 2)), (Fill(2, 5, 101, 2),))
        self.assertEqual(snapshot.ask, Level(101, 4))
        self.assertEqual(
            submit_order(book, Order(6, 1, 102, 3)),
            (Fill(2, 6, 101, 1), Fill(4, 6, 101, 1)),
        )
        self.assertEqual(read_quote(book), Quote(Level(102, 1), Level(104, 4)))

    def test_empty_and_invalid(self) -> None:
        book = Book({}, {})
        for q in (-1, 0):
            self.assertEqual(submit_order(book, Order(1, 1, 10, q)), "invalid_quantity")
        self.assertEqual(read_quote(book), Quote(None, None))
        self.assertEqual(submit_order(book, Order(2, -1, 10, 2)), ())
        self.assertIsNone(get_mid2(read_quote(book)))
        self.assertEqual(submit_order(book, Order(3, 1, 12, 2)), (Fill(2, 3, 10, 2),))
        self.assertEqual(book, Book({}, {}))

    def test_replay_all_levels(self) -> None:
        fifo, lifo = Book({}, {}), Book({}, {})
        rng = Random(12)
        changes = 0
        for i in range(1000):
            order = Order(
                i, 1 if rng.getrandbits(1) else -1, rng.randint(1, 9), rng.randint(1, 6)
            )
            _, changed = replay_order(fifo, lifo, order)
            changes += changed
            for left, right in ((fifo.bids, lifo.bids), (fifo.asks, lifo.asks)):
                self.assertEqual(left.keys(), right.keys())
                for p, queue in left.items():
                    self.assertEqual(
                        sum(o.remaining for o in queue),
                        sum(o.remaining for o in right[p]),
                    )
        self.assertGreater(changes, 0)
