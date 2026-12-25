import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from csbt.config import CAPITAL, DAY, START
from csbt.costs import impact
from csbt.portfolio import Policy, build, candidates, directions, forecast, solve


class CostTests(unittest.TestCase):
    def test_rank_hysteresis(self):
        ranks = np.arange(1, 65)
        held = (ranks > 45) & (ranks <= 60)
        held[47] = False
        valid = np.ones_like(held)
        strict = candidates(ranks, valid, held, Policy(entry=45))
        self.assertEqual(set(ranks[strict]), set(range(1, 51)) - {48})
        loose = candidates(ranks, valid, held, Policy(entry=40, exit=60))
        self.assertEqual(len(loose), 50)
        self.assertEqual(ranks[loose].max(), 60)
        self.assertTrue(held[loose][ranks[loose] > 40].all())

    def test_last_closed_label(self):
        slopes = np.arange(60.0)
        expected = slopes[8:29].mean()
        slopes[29:] = -1e6
        self.assertEqual(forecast(slopes, 30, 21), expected)
        self.assertEqual(forecast(slopes, 20, 21), 0.0)

    def test_no_current_vwap_in_order(self):
        shape = (3, 50)
        x = np.ones(shape)
        m = SimpleNamespace(
            days=START + np.arange(3) * DAY,
            close_pre=x,
            mark=x.copy(),
            beta=x,
            sigma=x * 0.04,
            adv=x * 1e8,
        )
        features = (x * np.linspace(-1, 1, 50), x > 0, np.zeros(3))
        rank = x * np.arange(1, 51)
        w, _ = build(m, rank, features, Policy(), START + 3 * DAY)
        m.mark[1:] = 1e5
        other, _ = build(m, rank, features, Policy(), START + 3 * DAY)
        np.testing.assert_allclose(w, other)
        self.assertFalse(w[-1].any())

    def test_optimum_and_impact(self):
        rng = np.random.default_rng(91)
        n = 50
        alpha = np.linspace(-0.002, 0.002, n)
        beta = rng.uniform(0.5, 1.5, n)
        sigma = rng.uniform(0.02, 0.06, n)
        adv = rng.uniform(1e7, 1e8, n)
        old = np.sign(alpha) * 0.02
        p = Policy(horizon=5)
        w, _ = solve(alpha, beta, sigma, adv, old, alpha, p)
        self.assertAlmostEqual(w @ beta, 0.0)
        self.assertAlmostEqual(w.sum(), 0.0)
        self.assertAlmostEqual(abs(w).sum(), 1.0)
        self.assertLessEqual(abs(w).max(), 0.03)
        q = abs(w - old)
        np.testing.assert_allclose(sigma * np.sqrt(CAPITAL / adv) * q**1.5, impact(q, sigma, adv))
        # First-order inequality along a feasible segment, including fee kinks.
        v, _ = solve(alpha, beta, sigma, adv, old, alpha, replace(p, fee=0.0, impact=0.0))

        def value(z):
            q = abs(z - old)
            return (
                p.horizon * (alpha @ z - p.risk * np.sum((sigma * z) ** 2))
                - p.fee * q.sum()
                - p.impact * impact(q, sigma, adv).sum()
            )

        for a in (0.01, 0.1, 1.0):
            self.assertGreaterEqual(value(w) + 1e-12, value((1 - a) * w + a * v))

    def test_direction_repair(self):
        beta = np.arange(50.0)
        s, repaired = directions(beta, beta)
        self.assertTrue(repaired)
        self.assertEqual((s > 0).sum(), 25)

    def test_tracking_does_not_need_return_labels(self):
        shape = (4, 50)
        x = np.ones(shape)
        m = SimpleNamespace(
            days=START + np.arange(4) * DAY,
            close_pre=x,
            mark=x,
            beta=x,
            sigma=x * 0.04,
            adv=x * 1e8,
        )
        features = (x * np.linspace(-1, 1, 50), x > 0, None)
        rank = x * np.arange(1, 51)
        w, _ = build(m, rank, features, Policy(entry=45, risk=80.0, tracking=True), START + 4 * DAY)
        self.assertFalse(w[:, 45:].any())
        np.testing.assert_allclose(abs(w[:-1]).sum(1), 1.0)
