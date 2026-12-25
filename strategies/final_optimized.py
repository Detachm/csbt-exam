"""日频组合加整篮漂移再平衡。所有时刻均为 UTC。"""

from pathlib import Path

import numpy as np
import polars as pl

from csbt.config import START, STOP
from csbt.portfolio import optimized_weights, universe


def trigger(weights, initial, close, volume, threshold, fixed_hour=None):
    drift = np.abs(weights * (close / initial - 1)).sum(axis=1)
    eligible = drift >= threshold if fixed_hour is None else np.arange(2, 24) == fixed_hour
    hits = np.flatnonzero(eligible & (volume > 0).all(axis=1) & np.isfinite(drift))
    return (hits[0], drift[hits[0]]) if hits.size else (None, None)


def plan(full, data, threshold=0.03, fixed_hour=None):
    offset = np.searchsorted(full.days, START)
    m = full.window(START, STOP)
    ix = np.argsort(universe(m), axis=1, kind="stable")[:, :55]
    with np.load(Path(data) / "drift.npz") as bars:
        np.testing.assert_array_equal(bars["days"], m.days)
        np.testing.assert_array_equal(bars["symbols"], m.symbols[ix])
        close, volume, vwap = (bars[key] for key in ("close", "volume", "vwap"))
    resets = np.full_like(m.mark, np.nan)
    events = []

    def previous(t, old):
        d = t - offset
        if d < 0 or not old.any():
            return full.mark[t]
        use = old[ix[d]] != 0
        j = ix[d, use]
        if len(j) != np.count_nonzero(old):
            raise ValueError("日内行情未覆盖全部持仓")
        k, drift = trigger(
            old[j], m.mark[d, j], close[d][:, use], volume[d][:, use], threshold, fixed_hour
        )
        if k is None:
            return full.mark[t]
        px = vwap[d, k, use]
        if not (np.isfinite(px) & (px > 0)).all():
            return full.mark[t]
        resets[d, j] = px
        turnover = abs(old[j] * (px / m.mark[d, j] - 1)).sum()
        events.append((m.days[d], k + 2, drift, turnover))
        last = full.mark[t].copy()
        last[j] = px
        return last

    weights = optimized_weights(full, previous_fill=previous)
    # 末日只平仓，不调用优化器，故需补处理倒数第二日。
    last = offset + len(m.days) - 2
    previous(last, weights[last])
    return (
        weights,
        resets,
        pl.DataFrame(
            events,
            orient="row",
            schema={
                "day_ms": pl.Int64,
                "hour_utc": pl.Int64,
                "drift": pl.Float64,
                "traded_fraction": pl.Float64,
            },
        ),
    )
