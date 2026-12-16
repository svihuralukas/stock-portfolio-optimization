"""Inštancia úlohy: ceny aktív v optimalizačnom a testovacom období + pravidlá portfólia.

Obdobia aj zoznam aktív sú vstupné parametre (make_instance, load_instance).
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import (BIG_INSTANCE, ETFS, INSTANCES, STOCKS, firms_until,
                       ranking_year)

ROOT = Path(__file__).resolve().parents[2]
PRICES_CSV = ROOT / "data" / "prices.csv"


@dataclass(frozen=True)
class Instance:
    name: str
    assets: tuple             # názvy aktív (predvolene 15 ETF + 15 akcií)
    train_dates: np.ndarray   # dni optimalizačného obdobia
    train_prices: np.ndarray  # tvar (dni, aktíva)
    test_dates: np.ndarray
    test_prices: np.ndarray
    available: np.ndarray     # (O5) aktívum má ceny počas celého optimalizačného obdobia
    tuning: bool = False      # ladiaca inštancia (nejde do záverečného porovnania)
    budget: float = 10_000.0
    kmin: int = 5             # (O3) najmenej aktív
    kmax: int = 10            # (O3) najviac aktív
    wmin: float = 0.05        # (O4) najmenší podiel vybraného aktíva
    wmax: float = 0.30        # (O4) najväčší podiel vybraného aktíva

    @property
    def n(self):
        return len(self.assets)

    def prices(self, period):
        return self.train_prices if period == "train" else self.test_prices

    def with_rules(self, **kw):
        """Kópia inštancie s inými pravidlami (napr. kmax=15, wmax=0.4)."""
        return replace(self, **kw)


def _window(prices, years):
    start, end = years
    return prices.loc[f"{start}-01-01":f"{end}-12-31"]


UNIVERSES = ("etf+akcie", "etf")


def make_instance(name, train_years, test_years, assets, tuning=False, prices_csv=PRICES_CSV):
    """Vytvorí inštanciu z ľubovoľných období a zoznamu aktív.

    train_years, test_years -- dvojice rokov (od, do) vrátane, napr. (2014, 2017);
    assets -- zoznam tickerov, ktoré sú v data/prices.csv.
    """
    if train_years[1] >= test_years[0]:
        raise ValueError(f"{name}: testovacie obdobie musí začať až po optimalizačnom")
    all_prices = pd.read_csv(prices_csv, index_col=0, parse_dates=True)[list(assets)]
    train = _window(all_prices, train_years)
    test = _window(all_prices, test_years)
    if len(train) == 0 or len(test) == 0:
        raise ValueError(f"{name}: pre zvolené obdobie nie sú dáta")
    available = train.notna().all().to_numpy()
    # O5 overujeme len na optimalizačnom období (to investor v čase rozhodnutia pozná).
    # Na testovacom období musí mať ceny každé dostupné aktívum, inak by simulácia nebola možná.
    missing_test = [a for a, ok in zip(assets, available) if ok and test[a].isna().any()]
    if missing_test:
        raise ValueError(f"{name}: chýbajú testovacie ceny pre {missing_test}")
    return Instance(
        name=name,
        assets=tuple(assets),
        train_dates=train.index.to_numpy(),
        train_prices=train.to_numpy(dtype=float),
        test_dates=test.index.to_numpy(),
        test_prices=test.to_numpy(dtype=float),
        available=available,
        tuning=tuning,
    )


def load_instance(name, prices_csv=PRICES_CSV, train_years=None, test_years=None,
                  universe="etf+akcie"):
    """Načíta inštanciu podľa názvu ('ladiaca', 'I1', 'I2', 'I3').

    Obdobia a zoznam aktív sú vstupné parametre; bez nich sa použijú hodnoty z universe.py:
      train_years, test_years -- iné optimalizačné / testovacie obdobie, napr. train_years=(2016, 2017);
      universe -- "etf+akcie" (15 ETF + 15 najväčších firiem, predvolené) alebo "etf" (len 15 ETF,
                  bez výberu firiem podľa veľkosti).
    """
    if universe not in UNIVERSES:
        raise ValueError(f"universe musí byť jedno z {UNIVERSES}")
    spec = {s[0]: s for s in INSTANCES}[name]
    _, default_train, default_test, rank_year, tuning = spec
    assets = ETFS + STOCKS[rank_year] if universe == "etf+akcie" else list(ETFS)
    return make_instance(name, train_years or default_train, test_years or default_test,
                         assets, tuning, prices_csv)


def load_all(prices_csv=PRICES_CSV):
    return {s[0]: load_instance(s[0], prices_csv) for s in INSTANCES}


def load_big(prices_csv=PRICES_CSV):
    """Väčšia inštancia (M4): obdobia I3, 15 ETF + 22 firiem zo všetkých rebríčkov 2010–2019."""
    name, train, test = BIG_INSTANCE
    return make_instance(name, train, test, ETFS + firms_until(train[0] - 1), prices_csv=prices_csv)


def load_window(test_years, train_len, prices_csv=PRICES_CSV):
    """Posuvné okno (M4): optimalizačné obdobie `train_len` rokov tesne pred testovacím.

    Firmy podľa najnovšieho rebríčka zostaveného pred začiatkom optimalizačného obdobia."""
    train = (test_years[0] - train_len, test_years[0] - 1)
    assets = ETFS + STOCKS[ranking_year(train[0])]
    name = f"{test_years[0]}-{test_years[1]}/{train_len}r"
    return make_instance(name, train, test_years, assets, prices_csv=prices_csv)
