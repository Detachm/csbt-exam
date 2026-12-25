import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from scripts.build_data import DAY, START, rank_pool, rolling_vol, symbol_data
from scripts.download import STEP, compress_klines


class DataTests(unittest.TestCase):
    def test_vwap_and_boundaries(self):
        t = START + np.arange(288) * STEP
        base = 1.0 + np.arange(288)
        price = 100.0 + np.arange(288)
        df = pl.DataFrame(dict(open_time=t, close=price, volume=base, quote_volume=price * base))
        result = compress_klines(df, "2022-10")
        self.assertAlmostEqual(result["vwap"][0], np.average(price[1:12], weights=base[1:12]))
        self.assertEqual(result["hours"][0, -1], price[-1])
        self.assertAlmostEqual(result["volume"][0], (price * base).sum())
        broken = df.filter(pl.col("open_time") != START + STEP)
        self.assertTrue(np.isnan(compress_klines(broken, "2022-10")["vwap"][0]))
        with self.assertRaises(ValueError):
            compress_klines(pl.concat([df, df.head(1)]), "2022-10")

    def test_hourly_window(self):
        prices = np.random.default_rng(7).uniform(10, 11, (33, 24))
        v = rolling_vol(prices)
        self.assertTrue(np.isnan(v[30]))
        end = prices[:31].ravel()[-721:]
        self.assertAlmostEqual(v[31], np.std(end[1:] / end[:-1] - 1, ddof=1))
        prices[31:] = 123
        self.assertEqual(v[31], rolling_vol(prices)[31])
        prices[2, 3] = np.nan
        self.assertTrue(np.isnan(rolling_vol(prices)[31]))

    def test_listing_and_no_future_selection(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.npz"
            n = 35
            days = START + np.arange(n) * DAY
            vwap = np.full(n, 1.0)
            vwap[31] = np.nan
            last = days + DAY - STEP
            vol = np.arange(n, dtype=float) + 1

            def build():
                np.savez(
                    path,
                    day=days,
                    volume=vol,
                    hours=np.ones((n, 24)),
                    first=days + STEP,
                    last=last,
                    count=np.full(n, 288),
                    vwap=vwap,
                    calc_time=[START + 7],
                    last_funding_rate=[-0.0001],
                    funding_interval_hours=[8],
                )
                return symbol_data("AUSDT", [(path, 1, True)], defaultdict(list))

            p, f = build()
            self.assertIsNone(p["adv"][30])
            self.assertEqual(p["adv"][31], np.median(vol[1:31]))
            self.assertTrue(rank_pool(p)["in_pool"][31])
            self.assertEqual(f["time_ms"][0], START + 7)
            vol[31:] *= 99
            vwap[31] = 99
            self.assertTrue(
                p.head(32).drop("exec_price").equals(build()[0].head(32).drop("exec_price"))
            )

            # Stale quotes followed by relisting must restart the 30-day clock.
            last[29] = days[29] + STEP
            self.assertIsNone(build()[0]["adv"][31])

    def test_selection_ties_and_missing(self):
        p = pl.DataFrame(
            dict(
                day_ms=[START] * 152,
                symbol=[f"S{i:03}" for i in range(152)],
                adv=[None] + [1.0] * 151,
                close_pre=[1.0] * 152,
                quote_volume=[2.0] * 152,
                exec_price=[None] * 152,
                hourly_vol_30d=[0.1] * 152,
            )
        )
        result = rank_pool(p.reverse())
        self.assertEqual(result["in_pool"].sum(), 150)
        self.assertEqual(result.filter(pl.col("in_pool"))["symbol"][-1], "S150")


if __name__ == "__main__":
    unittest.main()
