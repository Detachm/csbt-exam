"""Assemble the CSBT panel from the compact Binance archive cache."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from scripts.download import DAY, jobs, month_start, run

FIRST = month_start("2022-08")
START = month_start("2022-10")
TEST = month_start("2023-01")
STOP = month_start("2026-05")
DAYS = np.arange(FIRST, STOP, DAY)
FIELDS = [
    "day_ms",
    "symbol",
    "close_pre",
    "quote_volume",
    "hourly_vol_30d",
    "exec_price",
    "in_pool",
]


def rolling_vol(hours):
    """At midnight D use the 720 hourly returns ending just before D."""
    closes = hours.reshape(-1)
    returns = closes[1:] / closes[:-1] - 1
    std = pl.Series(returns).fill_nan(None).rolling_std(720, min_samples=720, ddof=1)
    # return[22] ends with the first day's 24th hourly close.
    return np.r_[np.nan, std.to_numpy()[22::24][:-1]]


def symbol_data(symbol, parts, gaps):
    n = len(DAYS)
    hours = np.full((n, 24), np.nan)
    volume = np.full(n, np.nan)
    exec_price = np.full(n, np.nan)
    first = np.full(n, np.iinfo(np.int64).max)
    last = np.full(n, -1)
    rates = []
    for path, size, candles in parts:
        with np.load(path) as data:
            if size:
                t = data["calc_time"]
                if len(t) == 0 or np.any(t < FIRST) or np.any(t >= STOP):
                    raise ValueError(f"Invalid settlement timestamps {path}")
                rates.append(
                    np.column_stack((t, data["last_funding_rate"], data["funding_interval_hours"]))
                )
            if not candles:
                gaps["funding_only"].append(f"{symbol}/{path.stem}")
                continue
            days = data["day"]
            idx = (days - FIRST) // DAY
            q = data["volume"]
            active = q > 0
            if path.parent.name != symbol:
                # A reused ticker may have both archives in one month. Never
                # overwrite a positive-volume day or count the same trade twice.
                active &= ~np.isfinite(volume[idx])
                for day in days[active]:
                    gaps["restored_settled_days"].append(f"{symbol}/{int(day)}")
            elif active.any() and not size:
                gaps["trading_without_funding_file"].append(f"{symbol}/{path.stem}")
            first[idx[active]] = data["first"][active]
            last[idx[active]] = data["last"][active]
            hours[idx[active]] = data["hours"][active]
            volume[idx[active]] = q[active]
            exec_price[idx[active]] = data["vwap"][active]
            for day in days[active & (data["count"] != 288)]:
                gaps["partial_candle_days"].append(f"{symbol}/{int(day)}")
    if not rates:
        raise ValueError(f"No funding history for {symbol}")
    time, rate, interval = np.concatenate(rates).T
    funding = pl.DataFrame(
        dict(
            symbol=np.repeat(symbol, len(time)),
            time_ms=time.astype(np.int64),
            rate=rate,
            interval_hours=interval.astype(np.int64),
        )
    )
    # Distinguish a new trading spell from old history after a gap.
    missing = ~np.isfinite(volume)
    # A stale close followed by new trading also starts a new spell, even
    # when the restart occurs the very next calendar day (e.g. MINA).
    live = np.r_[False, last[:-1] >= DAYS[1:] - DAY // 3]
    starts = np.where(~missing & ~live, first, -1)
    listed = np.r_[-1, np.maximum.accumulate(starts)[:-1]]
    previous = np.r_[np.nan, volume[:-1]]
    close_pre = np.r_[np.nan, hours[:-1, -1]]
    adv = pl.Series(previous).fill_nan(None).rolling_median(30, min_samples=30).to_numpy()
    # After delisting the archive can repeat a flat candle for months. Use only
    # information available at D, including the prior 8 hours of volume.
    eligible = (
        live & (listed >= 0) & (DAYS - listed >= 30 * DAY) & np.isfinite(close_pre) & (adv > 0)
    )
    for day in DAYS[(DAYS >= START) & np.isfinite(previous) & ~live]:
        gaps["stale_at_midnight"].append(f"{symbol}/{int(day)}")
    # Preserve exit prices outside the pool. Today's execution cannot affect eligibility.
    keep = (DAYS >= START) & (np.isfinite(previous) | np.isfinite(exec_price))
    panel = pl.DataFrame(
        dict(
            day_ms=DAYS[keep],
            symbol=np.repeat(symbol, keep.sum()),
            close_pre=close_pre[keep],
            quote_volume=previous[keep],
            hourly_vol_30d=rolling_vol(hours)[keep],
            exec_price=exec_price[keep],
            adv=np.where(eligible[keep], adv[keep], np.nan),
        )
    )
    return panel.fill_nan(None), funding.filter(pl.col("time_ms") >= START - 7 * DAY)


def rank_pool(panel):
    # Sort symbols first so identical volumes have deterministic tie breaks.
    panel = panel.sort("day_ms", "symbol")
    rank = pl.col("adv").rank(method="ordinal", descending=True).over("day_ms")
    return panel.with_columns((rank <= 150).fill_null(False).alias("in_pool")).select(FIELDS)


def assemble(out):
    paths = defaultdict(list)
    for cache, symbol, month, size, candles in jobs(out):
        path = cache / symbol / f"{month}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Resume download first.")
        paths[symbol].append((path, size, candles))
    settled = json.loads((out / "settled.json").read_text())
    for name, months in settled.items():
        symbol = name.split("SETTLED")[0]
        if symbol in paths:
            paths[symbol].extend(
                (out / "cache" / name / f"{m}.npz", 0, True)
                for m in months
                if "2022-08" <= m <= "2026-04"
            )
    panels, rates = [], []
    gaps = defaultdict(list)
    for symbol, parts in paths.items():
        panel, funding = symbol_data(symbol, parts, gaps)
        if not panel.height:
            gaps["symbols_without_trades"].append(symbol)
        panels.append(panel)
        rates.append(funding)
    panel = rank_pool(pl.concat(panels))
    funding = pl.concat(rates).sort("symbol", "time_ms")
    (out / "coverage.json").write_text(json.dumps(gaps, ensure_ascii=False, indent=2))
    print("coverage", {k: len(v) for k, v in gaps.items()})
    return panel, funding


def validate(panel, funding):
    if (
        panel.dtypes
        != [pl.Int64, pl.String, pl.Float64, pl.Float64, pl.Float64, pl.Float64, pl.Boolean]
        or funding.columns != ["symbol", "time_ms", "rate", "interval_hours"]
        or funding.dtypes != [pl.String, pl.Int64, pl.Float64, pl.Int64]
    ):
        raise ValueError("Incorrect field names or types")
    if any(funding.null_count().row(0)) or any(
        panel.select("day_ms", "symbol", "in_pool").null_count().row(0)
    ):
        raise ValueError("Missing funding, key or membership")
    if (
        panel.columns != FIELDS
        or panel.select("day_ms", "symbol").is_duplicated().any()
        or funding.select("symbol", "time_ms").is_duplicated().any()
    ):
        raise ValueError("Schema mismatch or duplicate observations")
    if not np.array_equal(panel["day_ms"].unique().sort().to_numpy(), DAYS[DAYS >= START]):
        raise ValueError("Day coverage mismatch")
    if (
        not funding["rate"].is_finite().all()
        or funding["interval_hours"].min() <= 0
        or funding["time_ms"].max() >= STOP
        or funding["time_ms"].min() < START - 7 * DAY
    ):
        raise ValueError("Invalid funding values")
    for name in ["close_pre", "quote_volume", "exec_price", "hourly_vol_30d"]:
        values = panel[name].drop_nulls().to_numpy()
        if not np.isfinite(values).all() or np.any(
            values < 0 if name == "hourly_vol_30d" else values <= 0
        ):
            raise ValueError(f"Invalid {name}")
    test = panel.filter(pl.col("day_ms") >= TEST)
    pool = test.filter(pl.col("in_pool"))
    counts = test.group_by("day_ms").agg(pl.col("in_pool").sum())["in_pool"]
    if counts.max() > 150 or counts.min() == 0 or pool["close_pre"].null_count():
        raise ValueError("Pool check failed")
    settlements = funding.select(
        "symbol", ((pl.col("time_ms") // DAY) * DAY).alias("day_ms")
    ).unique()
    no_rates = pool.join(settlements, on=["day_ms", "symbol"], how="anti")
    missing = {
        symbol: count
        for symbol, count in no_rates.group_by("symbol").len().sort("symbol").iter_rows()
    }
    return dict(
        pool_days_without_settlements=missing,
        panel_rows=panel.height,
        funding_rows=funding.height,
        symbols=panel["symbol"].n_unique(),
        funding_symbols=funding["symbol"].n_unique(),
        backtest_days=len(counts),
        pool_min=counts.min(),
        pool_max=counts.max(),
        days_below_150=(counts < 150).sum(),
        pool_symbols=pool["symbol"].n_unique(),
        pool_rows=pool.height,
        pool_missing_exec=pool["exec_price"].null_count(),
        pool_missing_vol=pool["hourly_vol_30d"].null_count(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--offline", action="store_true", help="assemble only from completed local cache"
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = Path("data")
    out.mkdir(exist_ok=True)
    if not args.offline:
        if not (out / "archives.json").exists():
            from scripts.archive_index import discover

            index = discover(out / "cache")
            (out / "archives.json").write_text(json.dumps(index, ensure_ascii=False, indent=2))
        if not (out / "klines.json").exists():
            from scripts.check_index import check

            check()
        run(out, args.workers)
        from scripts.settled import restore

        restore(out)
    panel, funding = assemble(out)
    report = validate(panel, funding)
    for name, frame in (("panel", panel), ("funding", funding)):
        path = out / f"{name}.parquet"
        tmp = path.with_suffix(".part")
        frame.write_parquet(tmp, compression="zstd")
        if not frame.equals(pl.read_parquet(tmp)):
            raise ValueError(f"Round-trip failed for {name}")
        tmp.replace(path)
        report[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
