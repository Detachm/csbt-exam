"""Cache compact monthly observations, keeping ZIP/CSV data only in memory."""

import calendar
import http.client
import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import polars as pl

DAY = 86_400_000
STEP = 300_000
ROOT = "data/futures/um/monthly"
LOCAL = threading.local()
EXCLUDE = set(
    """DEFI BTCDOM ALL BLUEBIRD FOOTBALL XAU XAG TSLA XPT XPD INTC HOOD MSTR AMZN CRCL COIN
PLTR COPPER EWY EWJ PAYP META NVDA GOOGL CL BZ NATGAS QQQ SPY AAPL TSM MU SNDK
MSFT AVGO BABA""".split()
)


def get(key):
    conn = getattr(LOCAL, "conn", None)
    if conn is None:
        conn = LOCAL.conn = http.client.HTTPSConnection("data.binance.vision", timeout=45)
    try:
        conn.request("GET", "/" + quote(key))
        response = conn.getresponse()
        data = response.read()
        if response.status == 404:
            return None
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        return data
    except Exception:
        conn.close()
        LOCAL.conn = None
        raise


def read_zip(raw, columns):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        (member,) = [name for name in z.namelist() if name.endswith(".csv")]
        csv = z.read(member)
    return pl.read_csv(csv, columns=list(columns), schema_overrides=columns)


def month_start(month):
    return int(
        datetime.fromisoformat(month + "-01").replace(tzinfo=timezone.utc).timestamp() * 1000
    )


def compress_klines(df, month):
    df = df.sort("open_time")
    t, close, volume, qv = (
        df[c].to_numpy() for c in ("open_time", "close", "volume", "quote_volume")
    )
    start = month_start(month)
    days = calendar.monthrange(*map(int, month.split("-")))[1]
    if (
        not len(t)
        or np.any(t % STEP)
        or np.any(np.diff(t) <= 0)
        or t[0] < start
        or t[-1] >= start + days * DAY
        or not np.isfinite(close + volume + qv).all()
        or np.any(close <= 0)
        or np.any(volume < 0)
        or np.any(qv < 0)
    ):
        raise ValueError(f"Invalid candles {month}")
    day, slot = np.divmod((t - start) // STEP, 288)
    rows = day[-1] + 1
    prices = np.full((rows, 288), np.nan)
    prices[day, slot] = close
    hours = prices[:, 11::12].copy()
    execution = (slot >= 1) & (slot < 12)
    base = np.bincount(day[execution], weights=volume[execution], minlength=rows)
    quote = np.bincount(day[execution], weights=qv[execution], minlength=rows)
    valid = (np.bincount(day[execution], minlength=rows) == 11) & (base > 0)
    vwap = np.divide(quote, base, out=np.full(rows, np.nan), where=valid)
    count = np.bincount(day, minlength=rows)
    traded = np.where(volume > 0, t, -1)
    first = np.full(rows, np.iinfo(np.int64).max)
    np.minimum.at(first, day[volume > 0], t[volume > 0])
    last = np.full(rows, -1)
    np.maximum.at(last, day, traded)
    return dict(
        day=start + np.arange(rows) * DAY,
        hours=hours,
        volume=np.bincount(day, weights=qv),
        count=count,
        first=first,
        last=last,
        vwap=vwap,
    )


def save_month(task):
    directory, symbol, month, size, has_klines = task
    target = directory / symbol / (month + ".npz")
    if target.exists():
        return "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{ROOT}/klines/{symbol}/5m/{symbol}-5m-{month}.zip"
    result = {}
    if has_klines:
        raw = get(prefix)
        if raw is None:
            raise ValueError(f"Missing {prefix}")
        df = read_zip(
            raw,
            {
                "open_time": pl.Int64,
                "close": pl.Float64,
                "volume": pl.Float64,
                "quote_volume": pl.Float64,
            },
        )
        result = compress_klines(df, month)
    if size:
        raw = get(f"{ROOT}/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip")
        if raw is None or len(raw) != size:
            raise ValueError(f"Funding size mismatch for {symbol} {month}")
        f = read_zip(
            raw,
            {
                "calc_time": pl.Int64,
                "last_funding_rate": pl.Float64,
                "funding_interval_hours": pl.Int64,
            },
        )
        for col in f.columns:
            result[col] = f[col].to_numpy()
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    tmp.replace(target)
    return "ok"


def download(task):
    for i in range(5):
        try:
            return save_month(task)
        except Exception as exc:
            if i == 4:
                print("FAILED", task[1:], repr(exc), flush=True)
                return "failed"
            time.sleep(2 ** (i + 1))


def jobs(out):
    funding = json.loads((out / "archives.json").read_text())
    klines = json.loads((out / "klines.json").read_text())
    for symbol in sorted(funding.keys() | klines.keys()):
        if symbol[:-4] in EXCLUDE:
            continue
        rates = funding.get(symbol, {})
        candles = set(klines.get(symbol, []))
        for month in sorted(candles | rates.keys()):
            if not "2022-08" <= month <= "2026-04":
                continue
            yield out / "cache", symbol, month, rates.get(month, 0), month in candles


def run(out, workers=12):
    tasks = [t for t in jobs(out) if not (t[0] / t[1] / (t[2] + ".npz")).exists()]
    print(f"remaining {len(tasks)}", flush=True)
    failed = 0
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, status in enumerate(pool.map(download, tasks), 1):
            failed += status == "failed"
            if i % 100 == 0 or i == len(tasks) or i == 10:
                print(
                    f"{i}/{len(tasks)} failed={failed} elapsed={time.monotonic()-start:.0f}s",
                    flush=True,
                )
    if failed:
        raise RuntimeError(f"Retry {failed} failed downloads before assembly")


if __name__ == "__main__":
    run(Path("data"), 16)
