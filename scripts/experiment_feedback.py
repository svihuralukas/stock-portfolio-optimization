"""M3: reakcia na spätnú väzbu k M2.

(A) Dĺžka optimalizačného obdobia ako vstupný parameter: rovnaké testovacie obdobie,
    optimalizácia na posledných 2, 3 a 4 rokoch pred ním (4 roky = pôvodná inštancia).
    Zoznam akcií ostáva z rebríčka pred 4-ročným obdobím, takže ani kratšie obdobia
    nepoužívajú informácie z budúcnosti.
(B) Skreslenie výberom 15 najväčších firiem: rovnaká úloha len s 15 ETF (bez výberu firiem)
    oproti 15 ETF + 15 najväčším firmám.

SA+SLSQP, 20 000 ohodnotení, 5 behov (metóda je takmer deterministická); pri (B) aj priemer
2 000 náhodných prípustných portfólií. Výstup: results/m3_feedback.csv, report/tables/m3_feedback.tex.

    python scripts/experiment_feedback.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from portfolio.baselines import random_feasible  # noqa: E402
from portfolio.instance import load_instance  # noqa: E402
from portfolio.methods import sa_slsqp  # noqa: E402
from portfolio.model import check, evaluate  # noqa: E402
from portfolio.universe import ETFS, INSTANCES  # noqa: E402

BUDGET, RUNS, N_RANDOM = 20000, 5, 2000
LENGTHS = (2, 3, 4)


def optimize(inst, seed0):
    out = []
    for run in range(RUNS):
        w = sa_slsqp(inst, BUDGET, np.random.default_rng(seed0 + run))["w"]
        assert not check(w, inst)
        tr, te = evaluate(w, inst, "train"), evaluate(w, inst, "test")
        stocks = sum(x for a, x in zip(inst.assets, w) if a not in ETFS)
        out.append({"train_sharpe": tr["sharpe"], "test_sharpe": te["sharpe"],
                    "test_ann_return": te["ann_return"], "n_eff": tr["n_eff"], "podiel_akcii": stocks})
    return out


def random_mean(inst, seed):
    rng = np.random.default_rng(seed)
    return float(np.mean([evaluate(random_feasible(inst, rng), inst, "test")["sharpe"]
                          for _ in range(N_RANDOM)]))


def main():
    rows = []
    for name, train_years, test_years, _, tuning in INSTANCES:
        # (A) dĺžka optimalizačného obdobia
        for length in LENGTHS:
            inst = load_instance(name, train_years=(train_years[1] - length + 1, train_years[1]))
            for r in optimize(inst, 700):
                rows.append({"experiment": "dĺžka", "inštancia": name, "variant": f"{length} roky", **r})
        # (B) zoznam aktív
        for universe in ("etf+akcie", "etf"):
            inst = load_instance(name, universe=universe)
            rnd = random_mean(inst, 800)
            for r in optimize(inst, 900):
                rows.append({"experiment": "aktíva", "inštancia": name, "variant": universe,
                             "náhodné_test_sharpe": rnd, **r})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "m3_feedback.csv", index=False)
    s = df.groupby(["experiment", "inštancia", "variant"], sort=False).mean(numeric_only=True)
    print(s.round(4).to_string())
    write_table(s)


def fmt(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}").replace("-", "$-$")


def write_table(s):
    names = [i[0] for i in INSTANCES]
    lines = [r"\begin{tabular}{@{}l" + "rr" * len(names) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
             " & " + " & ".join("opt. & test" for _ in names) + r" \\", r"\midrule",
             r"\multicolumn{" + str(1 + 2 * len(names)) + r"}{@{}l}{\emph{(A) dĺžka optimalizačného obdobia (Sharpe)}} \\"]
    for length in LENGTHS:
        cells = []
        for n in names:
            r = s.loc[("dĺžka", n, f"{length} roky")]
            cells += [fmt(r.train_sharpe), fmt(r.test_sharpe)]
        lines.append(f"{length} roky" + (" (pôvodné)" if length == 4 else "") + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{" + str(1 + 2 * len(names)) + r"}{@{}l}{\emph{(B) zoznam aktív (Sharpe; podiel akcií v portfóliu)}} \\")
    for u, label in (("etf+akcie", "15 ETF + 15 firiem"), ("etf", "len 15 ETF")):
        cells = []
        for n in names:
            r = s.loc[("aktíva", n, u)]
            cells += [fmt(r.train_sharpe), fmt(r.test_sharpe)]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    cells = []
    for n in names:
        cells += [r"\multicolumn{2}{c}{" + f"{s.loc[('aktíva', n, 'etf+akcie')].podiel_akcii * 100:.0f}" + r"\,\%}"]
    lines.append(r"podiel akcií (15+15) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "report" / "tables" / "m3_feedback.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
