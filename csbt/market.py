"""把日频面板和资金费整理成 (天 × 币) 矩阵。"""
from pathlib import Path

import numpy as np
import polars as pl

from .config import BENCH, DAY, HOUR

PANEL = ["close_pre", "quote_volume", "hourly_vol_30d", "exec_price"]


def ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=np.isfinite(a) & np.isfinite(b) & (b > 0))


def lag(x, n):
    out = np.full(x.shape, np.nan)
    out[n:] = x[:-n]
    return out


def columnwise(x, f):
    """逐币做时间序列运算。"""
    frame = pl.DataFrame(x, schema=[str(j) for j in range(x.shape[1])]).fill_nan(None)
    return frame.select(f(pl.col(c)).alias(c) for c in frame.columns).fill_null(np.nan).to_numpy()


class Market:
    def __init__(self, panel, funding):
        self.funding = funding.sort("symbol", "time_ms")
        first, last = panel["day_ms"].min(), panel["day_ms"].max()
        self.days = np.arange(first, last + DAY, DAY)
        self.symbols = np.array(sorted(panel["symbol"].unique().to_list()))
        i = ((panel["day_ms"].to_numpy() - first) // DAY).astype(int)
        j = np.searchsorted(self.symbols, panel["symbol"].to_numpy().astype(str))
        shape = len(self.days), len(self.symbols)
        for name in PANEL:
            x = np.full(shape, np.nan)
            x[i, j] = panel[name].cast(pl.Float64).fill_null(np.nan).to_numpy()
            setattr(self, name, x)
        self.in_pool = np.zeros(shape, bool)
        self.in_pool[i, j] = panel["in_pool"].fill_null(False).to_numpy()

        self.ret = ratio(self.close_pre, lag(self.close_pre, 1)) - 1
        self.adv = columnwise(self.quote_volume, lambda c: c.rolling_median(30, min_samples=30))
        self.sigma = columnwise(self.ret, lambda c: c.rolling_std(30, min_samples=30))
        self.beta = self._beta()

        self.can_trade = self.exec_price > 0
        mark = np.where(self.can_trade, self.exec_price, self.close_pre)
        self.mark = columnwise(mark, lambda c: c.forward_fill())
        self.hold_funding = self._hold_funding()
        self.cost_adv = columnwise(self.adv, lambda c: c.forward_fill())
        self.cost_sigma = columnwise(self.sigma, lambda c: c.forward_fill())

    def _beta(self):
        """60 日对 BTC 的 β，向 1 收缩一半。"""
        names = [str(j) for j in range(len(self.symbols))]
        bench = self.ret[:, np.searchsorted(self.symbols, BENCH)]
        frame = pl.DataFrame(self.ret, schema=names).with_columns(bench=pl.Series(bench)).fill_nan(None)
        cov = frame.select(pl.rolling_cov(c, "bench", window_size=60, min_samples=60).alias(c) for c in names)
        var = frame.select(pl.col("bench").rolling_var(60, min_samples=60)).fill_null(np.nan).to_numpy()
        return 0.5 * ratio(cov.fill_null(np.nan).to_numpy(), var) + 0.5

    def _hold_funding(self):
        """持有期 (T 01:00, T+1 01:00] 内各次结算费率之和。"""
        t = self.funding["time_ms"].to_numpy()
        name = self.funding["symbol"].to_numpy().astype(str)
        j = np.minimum(np.searchsorted(self.symbols, name), len(self.symbols) - 1)
        i = -((self.days[0] + HOUR - t) // DAY) - 1
        keep = (self.symbols[j] == name) & (i >= 0) & (i < len(self.days))
        out = np.zeros(self.mark.shape)
        np.add.at(out, (i[keep], j[keep]), self.funding["rate"].to_numpy()[keep])
        return out

    def window(self, start, stop):
        """截取 [start, stop) 的行。"""
        rows = (self.days >= start) & (self.days < stop)
        out = object.__new__(Market)
        for key, value in vars(self).items():
            same = isinstance(value, np.ndarray) and key != "symbols"
            setattr(out, key, value[rows] if same else value)
        return out


def load(folder):
    folder = Path(folder)
    return Market(pl.read_parquet(folder / "panel.parquet"), pl.read_parquet(folder / "funding.parquet"))
