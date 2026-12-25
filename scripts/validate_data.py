"""Independent read-back using the original exam Market class."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from csbt.config import DAY, START, STOP
from csbt.market import load
from scripts.build_data import validate


def main():
    folder = Path("data")
    p = pl.read_parquet(folder / "panel.parquet")
    f = pl.read_parquet(folder / "funding.parquet")
    report = validate(p, f)
    m = load(folder).window(START, STOP)
    np.testing.assert_array_equal(m.days, np.arange(START, STOP, DAY))
    mask = m.in_pool
    if not np.isfinite(m.adv[mask]).all() or np.any(m.adv[mask] <= 0):
        raise ValueError("Pool membership without 30-day ADV")
    if (
        report["pool_missing_exec"]
        or report["pool_missing_vol"]
        or not np.isfinite(m.sigma[mask]).all()
    ):
        raise ValueError("Missing execution price or volatility in pool")
    # Independent rolling medians on the daily raw values, including warmup.
    full = load(folder)
    start = np.searchsorted(full.days, START)
    for t, row in enumerate(mask, start=start):
        expected = np.median(full.quote_volume[t - 29 : t + 1, row], axis=0)
        np.testing.assert_allclose(full.adv[t, row], expected)
    b = np.flatnonzero(m.symbols == "BTCUSDT")
    if len(b) != 1 or not m.can_trade[:, b].all():
        raise ValueError("BTC series missing")
    np.testing.assert_allclose(m.beta[:, b], 1.0, atol=1e-7)
    report.update(
        missing_beta=int((mask & ~np.isfinite(m.beta)).sum()),
        missing_sigma=int((mask & ~np.isfinite(m.sigma)).sum()),
        min_beta_eligible=int((mask & np.isfinite(m.beta)).sum(axis=1).min()),
        intervals=sorted(f["interval_hours"].unique().to_list()),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
