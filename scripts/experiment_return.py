"""M4 (spätná väzba k M3): hodnotenie podľa zmeny hodnoty investície namiesto Sharpe.

Pri držbe bez zmien je konečná hodnota portfólia lineárna v podieloch: V(T)/V(0) = sum_i w_i g_i,
kde g_i je rast aktíva i za celé optimalizačné obdobie. Maximalizácia konečnej hodnoty pri pravidlách
O1–O5 sa preto dá vyriešiť presne bez prehľadávania: 30 % do troch aktív s najväčším rastom a 5 % do
4. a 5. (dôkaz v docstringu funkcie max_value). Porovnávame toto portfólio s portfóliom s najvyšším
Sharpe (SA+SLSQP, 5 000 ohodnotení), 1/N a priemerom náhodných prípustných portfólií – na 5 inštanciách
a na 7 posuvných oknách (4-ročné optimalizačné obdobie).

    python scripts/experiment_return.py     # results/m4_return.csv, tabuľka report/tables/m4_return.tex
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from portfolio.baselines import random_feasible  # noqa: E402
from portfolio.instance import load_all, load_big, load_window  # noqa: E402
from portfolio.methods import sa_slsqp  # noqa: E402
from portfolio.model import check, evaluate  # noqa: E402
from portfolio.universe import WINDOW_TESTS  # noqa: E402

RES = ROOT / "results"
TAB = ROOT / "report" / "tables"


def max_value(inst):
    """Prípustné portfólio s najväčšou konečnou hodnotou na optimalizačnom období (presné riešenie).

    Cieľ sum_i w_i g_i je lineárny. Pri pevnom výbere K aktív je optimum dať čo najviac (u) aktívam
    s najväčším rastom a zvyšok minimom (l). Pridanie aktíva nad K = 5 vynúti presun aspoň l z lepšieho
    aktíva na horšie, takže K = 5 je optimálne: pri l = 5 %, u = 30 % je to 30/30/30/5/5 % pre 5 aktív
    s najväčším rastom (všeobecne: zaplniť po u, zvyšok rozdeliť, každé aspoň l)."""
    p = inst.train_prices
    g = np.where(inst.available, p[-1] / p[0], -np.inf)
    order = np.argsort(-g)
    w = np.zeros(inst.n)
    k = inst.kmin
    w[order[:k]] = inst.wmin
    rest = 1.0 - k * inst.wmin
    for i in order[:k]:
        add = min(inst.wmax - inst.wmin, rest)
        w[i] += add
        rest -= add
    assert not check(w, inst)
    return w


def job(args):
    kind, key = args
    inst = {"inšt": lambda: {**load_all(), "I3-veľká": load_big()}[key],
            "okno": lambda: load_window(key, 4)}[kind]()
    out = []
    w_val = max_value(inst)
    w_sh = sa_slsqp(inst, 5000, np.random.default_rng(400))["w"]
    eq = inst.available / inst.available.sum()
    rng = np.random.default_rng(0)
    rnd = [random_feasible(inst, rng) for _ in range(2000)]
    for name, ws in (("max. konečná hodnota", [w_val]), ("max. Sharpe", [w_sh]), ("1/N", [eq]),
                     ("náhodné (priemer)", rnd)):
        tr = pd.DataFrame([evaluate(w, inst, "train") for w in ws]).mean(numeric_only=True)
        te = pd.DataFrame([evaluate(w, inst, "test") for w in ws]).mean(numeric_only=True)
        out.append({"typ": kind, "inštancia": inst.name if kind == "inšt" else f"{key[0]}–{key[1]}",
                    "portfólio": name, "train_final": tr["final_value"], "train_sharpe": tr["sharpe"],
                    "test_sharpe": te["sharpe"], "test_ann_return": te["ann_return"],
                    "test_ann_vol": te["ann_vol"], "test_max_drawdown": te["max_drawdown"],
                    "test_final": te["final_value"], "n_eff": tr["n_eff"],
                    "aktíva": " ".join(f"{inst.assets[i]}:{w_val[i]:.2f}" for i in np.flatnonzero(w_val > 0))
                    if name == "max. konečná hodnota" else ""})
    return out


def main():
    jobs = [("inšt", n) for n in ("ladiaca", "I1", "I2", "I3", "I3-veľká")] + [("okno", t) for t in WINDOW_TESTS]
    with Pool() as pool:
        df = pd.DataFrame([r for rows in pool.map(job, jobs) for r in rows])
    df.to_csv(RES / "m4_return.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(df.drop(columns="aktíva").round(3).to_string(index=False))
        print(df[df["portfólio"] == "max. konečná hodnota"][["inštancia", "aktíva"]].to_string(index=False))
        w = df[df["typ"] == "okno"].groupby("portfólio", sort=False)[
            ["test_sharpe", "test_ann_return", "test_max_drawdown", "test_final"]].mean()
        print("Priemer cez 7 okien:\n", w.round(3).to_string())
    write_latex(df)


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$").replace(".", "{,}")


def money(x):
    return f"{x:,.0f}".replace(",", r"\,")


def write_latex(df):
    order = ["max. konečná hodnota", "max. Sharpe", "1/N", "náhodné (priemer)"]
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{optimalizačné obd.} & \multicolumn{4}{c}{testovacie obdobie} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}",
             r"Inšt. & Portfólio & Suma & Sharpe & Sharpe & Výnos & Prepad & Suma \\"]
    rows = df[df["typ"] == "inšt"]
    for n in rows["inštancia"].unique():
        lines.append(r"\midrule")
        for k, p in enumerate(order):
            r = rows[(rows["inštancia"] == n) & (rows["portfólio"] == p)].iloc[0]
            lines.append(f"{n if k == 0 else ''} & {p} & {money(r.train_final)} & {num(r.train_sharpe)} & "
                         f"{num(r.test_sharpe)} & {num(100 * r.test_ann_return, 1)} & "
                         f"{num(100 * r.test_max_drawdown, 1)} & {money(r.test_final)}" + r" \\")
    w = df[df["typ"] == "okno"].groupby("portfólio", sort=False).mean(numeric_only=True)
    lines.append(r"\midrule")
    for k, p in enumerate(order):
        r = w.loc[p]
        lines.append(f"{'7 okien (priemer)' if k == 0 else ''} & {p} & {money(r.train_final)} & {num(r.train_sharpe)} & "
                     f"{num(r.test_sharpe)} & {num(100 * r.test_ann_return, 1)} & "
                     f"{num(100 * r.test_max_drawdown, 1)} & {money(r.test_final)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "m4_return.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
