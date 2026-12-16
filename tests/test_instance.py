"""Overenie, že obdobia a zoznam aktív sú vstupné parametre inštancie (reakcia na spätnú väzbu k M2).

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from portfolio.instance import load_big, load_instance, load_window, make_instance  # noqa: E402
from portfolio.universe import ETFS, STOCKS, TRAIN_LENGTHS, WINDOW_TESTS, ranking_year  # noqa: E402
from portfolio.baselines import (hill_climb, random_equal, random_feasible,  # noqa: E402
                                 random_search, top_k_sharpe)
from portfolio.methods import SharpeGrad, genetic_algorithm, sa_slsqp  # noqa: E402
from portfolio.model import Evaluator, check, evaluate  # noqa: E402


class TestInstanceParameters(unittest.TestCase):
    def test_default_is_unchanged(self):
        inst = load_instance("I1")
        self.assertEqual(inst.n, 30)
        self.assertEqual(str(inst.train_dates[0])[:4], "2014")
        self.assertEqual(str(inst.train_dates[-1])[:4], "2017")
        self.assertEqual(str(inst.test_dates[0])[:4], "2018")

    def test_custom_periods(self):
        inst = load_instance("I1", train_years=(2016, 2017), test_years=(2018, 2019))
        self.assertEqual(str(inst.train_dates[0])[:4], "2016")
        self.assertEqual(str(inst.test_dates[-1])[:4], "2019")
        # kratšie optimalizačné obdobie = menej dní, rovnaké aktíva
        self.assertLess(len(inst.train_dates), len(load_instance("I1").train_dates))
        self.assertEqual(inst.assets, load_instance("I1").assets)

    def test_etf_universe(self):
        inst = load_instance("I2", universe="etf")
        self.assertEqual(inst.assets, tuple(ETFS))
        self.assertTrue(inst.available.all())

    def test_make_instance_any_assets(self):
        inst = make_instance("vlastná", (2012, 2015), (2016, 2017), ["SPY", "AGG", "GLD", "MSFT", "AAPL"])
        self.assertEqual(inst.n, 5)
        self.assertEqual(inst.train_prices.shape[1], 5)

    def test_availability_follows_period(self):
        # META sa obchoduje od mája 2012: v optimalizačnom období 2011-2014 nie je dostupná, v 2013-2014 áno
        early = make_instance("x", (2011, 2014), (2015, 2016), ["SPY", "META"])
        late = make_instance("x", (2013, 2014), (2015, 2016), ["SPY", "META"])
        self.assertFalse(early.available[1])
        self.assertTrue(late.available[1])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            load_instance("I1", train_years=(2014, 2018), test_years=(2018, 2020))  # prekryv
        with self.assertRaises(ValueError):
            load_instance("I1", universe="vsetko")


class TestM4Instances(unittest.TestCase):
    def test_big_instance_uses_only_past_rankings(self):
        big = load_big()
        self.assertEqual(big.n, 37)
        self.assertTrue(set(big.assets[15:]) <= {t for y in STOCKS if y <= 2019 for t in STOCKS[y]})
        self.assertTrue(str(big.train_dates[0]).startswith("2020"))

    def test_windows_no_lookahead(self):
        for test in WINDOW_TESTS:
            self.assertGreaterEqual(test[0], 2018)          # po dátach ladiacej inštancie
            for L in TRAIN_LENGTHS:
                inst = load_window(test, L)
                self.assertLess(inst.train_dates[-1], inst.test_dates[0])
                self.assertLess(ranking_year(test[0] - L), test[0] - L)
                self.assertEqual(inst.available.sum(), inst.n)


class TestUnavailableAsset(unittest.TestCase):
    """Aktívum bez cien počas optimalizačného obdobia (O5) nesmie pokaziť ohodnotenie (NaN)."""

    @classmethod
    def setUpClass(cls):
        # META nemá ceny od začiatku 2011 -> nedostupná; 6 dostupných aktív = len 7 možných výberov
        cls.inst = make_instance("x", (2011, 2014), (2015, 2016),
                                 ["SPY", "AGG", "GLD", "TLT", "XLV", "XLP", "META"])

    def test_evaluator_is_finite_and_matches_model(self):
        self.assertFalse(self.inst.available[-1])
        w = random_feasible(self.inst, np.random.default_rng(0))
        f = Evaluator(self.inst)(w)
        self.assertTrue(np.isfinite(f))
        self.assertAlmostEqual(f, evaluate(w, self.inst)["sharpe"], places=10)
        sg = SharpeGrad(self.inst)
        self.assertAlmostEqual(sg(w), f, places=10)
        self.assertTrue(np.isfinite(sg.grad(w)).all())

    def test_all_methods_finish_feasible(self):
        rng = np.random.default_rng
        results = [sa_slsqp(self.inst, 2000, rng(0)), genetic_algorithm(self.inst, 2000, rng(0)),
                   random_search(self.inst, 500, rng(0)), hill_climb(self.inst, 500, rng(0))]
        for r in results:
            w = r["w"] if isinstance(r, dict) else r[0]
            self.assertEqual(check(w, self.inst), [])
            self.assertEqual(w[-1], 0.0)
            self.assertTrue(np.isfinite(Evaluator(self.inst)(w)))
        for w in (top_k_sharpe(self.inst), random_equal(self.inst, rng(0))):
            self.assertEqual(check(w, self.inst), [])
            self.assertEqual(w[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
