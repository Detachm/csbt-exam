"""Retain hourly decision bars and delayed VWAP for decision-day top 55."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from csbt.config import START, STOP
from csbt.market import load
from scripts.download import ROOT, STEP, compress_klines, get, month_start, read_zip

CACHE = Path("data/micro5")


def fetch(job):
    symbol, month = job
    file = CACHE / f"{symbol}_{month}.npz"
    if file.exists():
        return
    for attempt in range(4):
        try:
            raw = get(f"{ROOT}/klines/{symbol}/5m/{symbol}-5m-{month}.zip")
            df = read_zip(
                raw,
                dict(
                    open_time=pl.Int64, close=pl.Float64, volume=pl.Float64, quote_volume=pl.Float64
                ),
            ).sort("open_time")
            check = compress_klines(df, month)
            with np.load(Path("data/cache") / symbol / (month + ".npz")) as old:
                np.testing.assert_allclose(check["hours"], old["hours"], rtol=1e-10)
            t, p, v, q = [
                df[k].to_numpy() for k in ("open_time", "close", "volume", "quote_volume")
            ]
            a = np.full((3, 31 * 288), np.nan)
            idx = (t - month_start(month)) // STEP
            a[:, idx] = [p, np.divide(q, v, out=np.full_like(p, np.nan), where=v > 0), q]
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, a=a.reshape(3, 31, 288))
            tmp.replace(file)
            return
        except Exception as exc:
            if attempt == 3:
                return (job, str(exc)[:120])
            time.sleep(1 + attempt)


@lru_cache(maxsize=240)
def archive(symbol, month):
    a = None
    for suffix in ("", "SETTLED", "SETTLEDSETTLED"):
        path = CACHE / f"{symbol}{suffix}_{month}.npz"
        if path.exists():
            with np.load(path) as data:
                b = data["a"]
            if a is None:
                a = b
            else:
                mask = np.nansum(a[2], axis=1) == 0
                a[:, mask] = b[:, mask]
    return a


def ranked(m):
    adv = np.where(m.in_pool & np.isfinite(m.adv) & (m.adv > 0), m.adv, -np.inf)
    return np.argsort(-adv, kind="stable", axis=1)[:, :55]


def main():
    CACHE.mkdir(exist_ok=True)
    m = load("data").window(START, STOP)
    ix = ranked(m)
    months = json.loads(Path("data/klines.json").read_text())
    months.update(json.loads(Path("data/settled.json").read_text()))
    dates = [str(np.datetime64(int(t), "ms"))[:10] for t in m.days]
    jobs = set()
    for date, row in zip(dates, ix):
        for name in m.symbols[row]:
            for suffix in ("", "SETTLED", "SETTLEDSETTLED"):
                symbol = name + suffix
                if date[:7] in months.get(symbol, []):
                    jobs.add((symbol, date[:7]))
    with ThreadPoolExecutor(8) as pool:
        errors = list(filter(None, pool.map(fetch, sorted(jobs))))
        if errors:
            raise RuntimeError(errors[:10])
    # At hour H the completed bar is H-5min. Fill H+5min to H+10min.
    slots = np.arange(2, 24) * 12
    shape = (len(ix), len(slots), 55)
    closes, prices, volume = [np.full(shape, np.nan) for _ in range(3)]
    for d, (date, row) in enumerate(zip(dates, ix)):
        for k, name in enumerate(m.symbols[row]):
            data = archive(name, date[:7])
            if data is None:
                raise ValueError((date, name))
            p, v, q = data[:, int(date[-2:]) - 1]
            closes[d, :, k], prices[d, :, k], volume[d, :, k] = (
                p[slots - 1],
                v[slots + 1],
                q[slots - 1],
            )
    np.savez_compressed(
        "data/drift.npz",
        days=m.days,
        symbols=m.symbols[ix],
        close=closes,
        vwap=prices,
        volume=volume,
    )


if __name__ == "__main__":
    main()
