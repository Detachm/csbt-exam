import unittest
from types import SimpleNamespace

import numpy as np
import polars as pl

from csbt.config import DAY, FEE, HOUR
from csbt.funding import funding_factor
from csbt.ledger import simulate
from csbt.market import Market
from csbt.portfolio import neutral_weights
from csbt.run import summarize


class FundingTests(unittest.TestCase):
    def test_event_mean_boundaries_missing_and_future(self):
        m = SimpleNamespace(
            days=np.array([7, 8, 20]) * DAY,
            symbols=["A", "B"],
            funding=pl.DataFrame(
                dict(
                    symbol=["A", "A", "A", "A", "A", "C"],
                    time_ms=[7 * DAY, -1, 0, 7 * DAY - 1, 7 * DAY + 3, DAY],
                    rate=[0.04, 0.9, 0.01, -0.03, 0.02, 0.8],
                    interval_hours=[8, 8, 4, 1, 4, 8],
                )
            ),
        )
        x = funding_factor(m)
        np.testing.assert_allclose(x[:, 0], [-0.01, 0.01, np.nan])
        self.assertTrue(np.isnan(x[:, 1]).all())
        m.funding = m.funding.filter(pl.col("time_ms") < 7 * DAY)
        np.testing.assert_allclose(funding_factor(m)[0], x[0])

    def test_holding_period_boundary(self):
        m = SimpleNamespace(
            days=np.array([0, DAY]),
            symbols=np.array(["A"]),
            mark=np.ones((2, 1)),
            funding=pl.DataFrame(
                dict(
                    symbol=["A"] * 4,
                    time_ms=[HOUR, HOUR + 1, DAY + HOUR, DAY + HOUR + 1],
                    rate=[0.5, 0.01, 0.02, -0.01],
                )
            ),
        )
        np.testing.assert_allclose(Market._hold_funding(m)[:, 0], [0.03, -0.01])


class PortfolioTests(unittest.TestCase):
    def check_weights(self, score, beta, cap):
        w = neutral_weights(score, beta, cap)
        self.assertTrue(np.isfinite(w).all())
        self.assertAlmostEqual(w[w > 0].sum(), 0.5)
        self.assertAlmostEqual(w[w < 0].sum(), -0.5)
        self.assertAlmostEqual(w @ np.nan_to_num(beta), 0.0)
        self.assertLessEqual(abs(w).max(), cap + 1e-9)
        return w

    def test_constant_and_missing_beta(self):
        w = self.check_weights([2, 1, -1, -2, 8, np.nan], [1, 1, 1, 1, np.nan, 1], 0.4)
        np.testing.assert_allclose(w, [2 / 6, 1 / 6, -1 / 6, -2 / 6, 0.0, 0.0])

    def test_beta_neutralization(self):
        b = np.array([0.8, 1.2, 0.8, 1.2])
        s = np.array([1.0, 1.0, -1.0, -1.0]) + 4 * b
        np.testing.assert_allclose(self.check_weights(s, b, 0.3), [0.25, 0.25, -0.25, -0.25])

    def test_binding_cap_and_direction_change(self):
        b = np.array([1.0, 0.8, 1.2, 0.8, 1.2, 1.0])
        s = np.array([100.0, 3.0, 2.0, 1.0, 0.0, -1.0])
        w = self.check_weights(s, b, 0.2)
        self.assertAlmostEqual(w[0], 0.2)
        self.assertGreater(w @ s, 0.0)

    def test_infeasible_or_no_signal(self):
        with self.assertRaises(ValueError):
            neutral_weights(np.arange(33), np.ones(33))
        with self.assertRaises(ValueError):
            neutral_weights(np.ones(50), np.ones(50))
        with self.assertRaises(ValueError):
            neutral_weights([1, -1, 2, -2], [1, 1, 1, 2], 0.25)


def market(prices):
    mark = np.asarray(prices, float)
    return SimpleNamespace(
        mark=mark,
        can_trade=np.isfinite(mark),
        in_pool=np.ones_like(mark, bool),
        hold_funding=np.zeros_like(mark),
        cost_sigma=np.full_like(mark, 0.02),
        cost_adv=np.full_like(mark, 1_000_000.0),
    )


class LedgerTests(unittest.TestCase):
    def test_drift_funding_and_costs(self):
        m = market([[100, 100], [110, 80], [99, 88]])
        m.hold_funding[:] = [[0.01, 0.02], [-0.01, 0.03], [1.0, 1.0]]
        targets = np.tile([0.5, -0.5], (3, 1))
        book = simulate(m, targets)
        np.testing.assert_allclose(book["weight"], [[0.5, -0.5], [0.5, -0.5], [0.0, 0.0]])
        np.testing.assert_allclose(book["price"], [[0.05, 0.1], [-0.05, -0.05], [0.0, 0.0]])
        np.testing.assert_allclose(book["funding"], [[-0.005, 0.01], [0.005, 0.015], [0.0, 0.0]])
        trades = np.array([[0.5, 0.5], [0.05, 0.1], [0.45, 0.55]])
        np.testing.assert_allclose(book["trade"], trades)
        np.testing.assert_allclose(book["impact"], 0.02 * trades**1.5)
        _, daily = summarize(np.arange(3) * DAY, book, 0.5)
        self.assertAlmostEqual(daily["net"].sum(), 0.075 - FEE * 2.15 - 0.01 * (trades**1.5).sum())
        self.assertEqual(targets[-1, 0], 0.5)

    def test_unfilled_order_and_frozen_position(self):
        m = market([[10, np.nan], [11, np.nan], [12, np.nan], [12, np.nan]])
        m.can_trade[1, 0] = False
        b = simulate(m, [[0.5, -0.5], [0.0, -0.5], [-0.2, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(b["trade"][:, 0], [0.5, 0.0, 0.8, 0.2])
        np.testing.assert_allclose(b["weight"][:, 0], [0.5, 0.55, -0.2, 0.0])
        np.testing.assert_allclose(b["price"][:, 0], [0.05, 0.05, 0.0, 0.0])
        for x in b.values():
            np.testing.assert_array_equal(x[:, 1], 0.0)

    def test_delisting_and_relisting(self):
        m = market([[100], [80], [1], [1]])
        m.can_trade[1] = m.in_pool[1] = False
        with self.assertWarns(RuntimeWarning):
            b = simulate(m, [[-0.5], [0.0], [0.0], [0.0]])
        np.testing.assert_allclose(b["trade"][:, 0], [0.5, 0.4, 0.0, 0.0])
        self.assertAlmostEqual(b["price"].sum(), 0.1)

    def test_missing_cost_on_trade(self):
        m = market([[100], [110]])
        m.cost_adv[0, 0] = np.nan
        with self.assertRaises(ValueError):
            simulate(m, [[0.5], [0.0]])

    def test_single_day_and_invalid_marks(self):
        self.assertEqual(simulate(market([[10]]), [[0.1]])["trade"].sum(), 0.0)
        with self.assertRaises(ValueError):
            simulate(market([[10], [np.nan]]), [[0.1], [0.0]])


if __name__ == "__main__":
    unittest.main()
