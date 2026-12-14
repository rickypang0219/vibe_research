"""Evaluate the exact one-step kernel and predictions on independent paths."""

import logging
from math import sqrt

import polars as pl
from polars import col as c

from simulate import DATA, OUT, PATHS, STEPS, TRAIN, K

logger = logging.getLogger(__name__)
KEY = ["bid", "ask", "ratio"]
METRICS = ["oracle", "reduced", "gain", "residual", "frequency", "theory"]


def load_paths(mode: str) -> pl.DataFrame:
    return pl.concat(
        [
            pl.read_parquet(DATA / f"{mode}-{i}.parquet").with_columns(path=pl.lit(i))
            for i in range(PATHS)
        ]
    )


def tail(depth: pl.Expr, mode: str) -> pl.Expr:
    if mode == "fixed":
        return (depth <= 2).cast(pl.Float64)
    return (depth <= 1) * 0.5 + (depth <= 3) * 0.5


def compute_kernel(frame: pl.DataFrame, mode: str, k: int = K) -> pl.DataFrame:
    inside = c("ask") - c("bid") - 1
    buy = (k + 1 - c("ask")) * tail(c("da"), mode)
    sell = c("bid") * tail(c("db"), mode)
    return frame.with_columns(
        up=(inside + buy) / (2 * k),
        down=(inside + sell) / (2 * k),
        ratio=c("db") / (c("db") + c("da")),
    )


def entropy(up: pl.Expr, down: pl.Expr) -> pl.Expr:
    def term(p: pl.Expr) -> pl.Expr:
        return -p * p.clip(lower_bound=1e-15).log(2)

    return term(up) + term(down) + term(1 - up - down)


def loss(up: pl.Expr, down: pl.Expr) -> pl.Expr:
    return -(
        pl.when(c("move") > 0)
        .then(up)
        .when(c("move") < 0)
        .then(down)
        .otherwise(1 - up - down)
    ).log(2)


def score_paths(frame: pl.DataFrame) -> pl.DataFrame:
    train = frame.filter(c("path") < TRAIN)
    test = frame.filter(c("path") >= TRAIN)
    groups = train.group_by(KEY).agg(n=pl.len(), u=c("up").sum(), d=c("down").sum())
    # One pseudo-observation at the same quotes with both depletion tails 1/2.
    inside = c("ask") - c("bid") - 1
    prior_up = (inside + (K + 1 - c("ask")) / 2) / (2 * K)
    prior_down = (inside + c("bid") / 2) / (2 * K)
    joined = test.join(groups, how="left", on=KEY).fill_null(0)
    reduced = loss(
        (c("u") + prior_up) / (c("n") + 1),
        (c("d") + prior_down) / (c("n") + 1),
    )
    oracle = loss(c("up"), c("down"))
    assert joined.select((oracle.is_finite() & reduced.is_finite()).all()).item()
    return (
        joined.group_by("path")
        .agg(
            events=pl.len(),
            unseen=(c("n") == 0).mean(),
            oracle=oracle.mean(),
            reduced=reduced.mean(),
            gain=(reduced - oracle).mean(),
            frequency=(c("move") != 0).mean(),
            theory=(c("up") + c("down")).mean(),
            residual=((c("move") != 0) - (c("up") + c("down"))).mean(),
        )
        .sort("path")
    )


def measure_information(frame: pl.DataFrame, paths: int) -> dict[str, float]:
    sample = frame.filter((c("path") >= TRAIN) & (c("path") < TRAIN + paths))
    values: dict[str, float] = {"paths": paths, "events": sample.height}
    values["full"] = sample.select(entropy(c("up"), c("down")).mean()).item()
    for name, keys in (("quotes", KEY[:2]), ("ratio", KEY)):
        groups = sample.group_by(keys).agg(pl.len().alias("n"), c("up", "down").mean())
        values[name] = groups.select(
            (c("n") * entropy(c("up"), c("down"))).sum() / sample.height
        ).item()
    values["depth_bits"] = values["ratio"] - values["full"]
    return values


def describe_market(frame: pl.DataFrame) -> pl.DataFrame:
    spread = c("ask") - c("bid")
    return (
        frame.with_columns(block=(c("event") - 1) // (STEPS // 4))
        .group_by("path", "block", maintain_order=True)
        .agg(
            missing=spread.is_null().sum(),
            eligible=c("eligible").sum(),
            spread=spread.mean(),
            depth=((c("db") + c("da")) / 2).mean(),
            trades=(c("traded") > 0).sum(),
            changed=c("allocation_changed").sum(),
            net=c("net").last(),
        )
    )


def measure_alignment(frame: pl.DataFrame, h: int) -> pl.DataFrame:
    mid = c("bid") + c("ask")
    future = mid.shift(-h).over("path")
    # Swap the future endpoints within disjoint pairs of independent paths.
    swap = (
        pl.when(c("path") % 2 == 0)
        .then(future.shift(-STEPS))
        .otherwise(future.shift(STEPS))
    )
    valid = mid.is_not_null() & future.is_not_null() & swap.is_not_null()
    side = (c("db") - c("da")).sign()
    return (
        frame.filter(c("path") >= TRAIN)
        .with_columns(
            score=pl.when(valid).then(side * (future - mid).sign()),
            control=pl.when(valid).then(side * (swap - mid).sign()),
        )
        .filter(c("event") <= STEPS - h)
        .group_by("path")
        .agg(
            coverage=c("score").is_not_null().mean(),
            alignment=c("score").mean(),
            control=c("control").mean(),
            excess=(c("score") - c("control")).mean(),
        )
        .sort("path")
        .with_columns(horizon=pl.lit(h))
    )


def summarize(frame: pl.DataFrame, metric: str) -> tuple[float, float]:
    values = frame[metric]
    mean, sd = values.mean(), values.std()
    assert isinstance(mean, float) and isinstance(sd, float)
    return mean, 2.04 * sd / sqrt(len(values))


def analyze() -> None:
    OUT.mkdir(exist_ok=True)
    scores: dict[str, pl.DataFrame] = {}
    for mode in ("fixed", "random"):
        raw = load_paths(mode)
        market = describe_market(raw)
        market.write_csv(OUT / f"{mode}_market.csv")
        horizons = pl.concat([measure_alignment(raw, 2**j) for j in range(11)])
        horizons.write_csv(OUT / f"{mode}_horizons.csv")
        sample = compute_kernel(raw.filter(c("eligible")), mode)
        test = sample.filter(c("path") >= TRAIN)
        ticks = pl.DataFrame({"tick": range(1, K + 1)})
        for key in ("bid", "ask"):
            counts = test.group_by(key).agg(
                (pl.len() / test.height).alias(key + "_mass")
            )
            ticks = ticks.join(counts, left_on="tick", right_on=key, how="left")
        ticks.fill_null(0).sort("tick").write_csv(OUT / f"{mode}_prices.csv")
        other = compute_kernel(test, "fixed" if mode == "random" else "random")
        test = test.with_columns(switch=other["up"] + other["down"])
        improve = (c("ask") - c("bid") - 1) / K
        weights = [
            (
                ((K + 1 - c("ask")) * (c("da") == d) + c("bid") * (c("db") == d))
                / (4 * K)
            )
            .mean()
            .alias(f"w{d}")
            for d in (2, 3)
        ]
        test.group_by("path").agg(
            *weights,
            improve=improve.mean(),
            deplete=(c("up") + c("down") - improve).mean(),
            switch=c("switch").mean(),
            crossing=((K + 1 - c("ask") + c("bid")) / (2 * K)).mean(),
            traded=(c("traded") > 0).mean(),
        ).sort("path").write_csv(OUT / f"{mode}_mechanism.csv")
        scores[mode] = score_paths(sample)
        scores[mode].write_csv(OUT / f"{mode}_scores.csv")
        info = pl.DataFrame([measure_information(sample, n) for n in (4, 8, 16, 32)])
        info.write_csv(OUT / f"{mode}_information.csv")
        logger.info("%s\n%s", mode, info)
        for metric in METRICS:
            logger.info("%s %.7f +/- %.7f", metric, *summarize(scores[mode], metric))
    diff = scores["random"].select(c("gain") - scores["fixed"]["gain"])
    logger.info("Paired gain difference %.7f +/- %.7f", *summarize(diff, "gain"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    analyze()
