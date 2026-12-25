import unittest
from types import SimpleNamespace

import numpy as np

from csbt.costs import impact
from csbt.ledger import simulate
from strategies.final_optimized import trigger


class DriftTests(unittest.TestCase):
    def test_first_liquid_hour_and_no_future_dependency(self):
        prices = np.ones((22, 2)) * 100
        prices[1:3] = [104, 96]
        volume = np.ones_like(prices)
        volume[1, 0] = 0
        args = (np.array([0.5, -0.5]), np.array([100.0, 100.0]), prices, volume, 0.03)
        k, drift = trigger(*args)
        self.assertEqual(k, 2)
        self.assertAlmostEqual(drift, 0.04)
        prices[3:] = 1e6
        self.assertEqual(trigger(*args), (k, drift))
        self.assertEqual(trigger(*args, fixed_hour=12)[0], 10)

    def test_quantity_fee_and_separate_impact(self):
        x = np.ones((2, 2))
        m = SimpleNamespace(
            mark=np.array([[100.0, 100.0], [132.0, 90.0]]),
            can_trade=x > 0,
            in_pool=x > 0,
            cost_adv=x * 1e7,
            cost_sigma=x * 0.04,
            hold_funding=x * 0.001,
        )
        w = np.array([[0.02, -0.02], [0.0, 0.0]])
        px = np.array([[120.0, 90.0], [np.nan, np.nan]])
        book = simulate(m, w, reset_prices=px)
        np.testing.assert_allclose(book["price"][0], [0.006, 0.002])
        np.testing.assert_allclose(book["trade"], [[0.024, 0.022], [0.022, 0.02]])
        np.testing.assert_allclose(book["funding"][0], [-0.00002, 0.00002])
        cost = lambda q: impact(np.array(q), m.cost_sigma[0], m.cost_adv[0])
        np.testing.assert_allclose(book["impact"][0], cost([0.02, 0.02]) + cost([0.004, 0.002]))
        px[0, 1] = np.nan
        with self.assertRaises(ValueError):
            simulate(m, w, reset_prices=px)
