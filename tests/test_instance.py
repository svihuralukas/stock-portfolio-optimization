"""Overenie, že obdobia a zoznam aktív sú vstupné parametre inštancie (reakcia na spätnú väzbu k M2).

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from portfolio.instance import load_instance, make_instance  # noqa: E402
from portfolio.universe import ETFS  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
