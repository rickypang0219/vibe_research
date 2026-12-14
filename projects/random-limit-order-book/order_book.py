from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple


class Order(NamedTuple):
    order_id: int
    side: Literal[1, -1]
    limit_tick: int
    quantity: int


class RestingOrder(NamedTuple):
    order_id: int
    remaining: int


type PriceLevels = dict[int, deque[RestingOrder]]


@dataclass
class Book:
    bids: PriceLevels
    asks: PriceLevels


class Fill(NamedTuple):
    maker_id: int
    taker_id: int
    price_tick: int
    quantity: int


class Level(NamedTuple):
    price_tick: int
    depth: int


class Quote(NamedTuple):
    bid: Level | None
    ask: Level | None


type SubmitResult = tuple[Fill, ...] | Literal["invalid_quantity"]
type SubmitOrder = Callable[[Book, Order], SubmitResult]
type ReadQuote = Callable[[Book], Quote]


def read_quote(book: Book) -> Quote:
    def level(prices: PriceLevels, tick: int | None) -> Level | None:
        if tick is None:
            return None
        return Level(tick, sum(row.remaining for row in prices[tick]))

    return Quote(
        level(book.bids, max(book.bids, default=None)),
        level(book.asks, min(book.asks, default=None)),
    )


def submit_order(book: Book, order: Order, *, lifo: bool = False) -> SubmitResult:
    if order.quantity <= 0:
        return "invalid_quantity"
    buy = order.side == 1
    own, other = (book.bids, book.asks) if buy else (book.asks, book.bids)
    fills: list[Fill] = []
    remaining = order.quantity
    end = -1 if lifo else 0
    while remaining and other:
        price = min(other) if buy else max(other)
        if order.side * (price - order.limit_tick) > 0:
            break
        queue = other[price]
        maker = queue[end]
        size = min(remaining, maker.remaining)
        fills.append(Fill(maker.order_id, order.order_id, price, size))
        remaining -= size
        if size < maker.remaining:
            queue[end] = RestingOrder(maker.order_id, maker.remaining - size)
        else:
            del queue[end]
            if not queue:
                del other[price]
    if remaining:
        own.setdefault(order.limit_tick, deque()).append(
            RestingOrder(order.order_id, remaining)
        )
    return tuple(fills)
