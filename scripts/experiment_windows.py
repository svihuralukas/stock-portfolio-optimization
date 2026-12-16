"""M4: preučenie – posuvné okná, dĺžka optimalizačného obdobia a strop podielu.

7 testovacích období po 2 roky (začiatok 2018–2024), optimalizačné obdobie 2, 3 alebo 4 roky
tesne pred testom, strop podielu u = 30 % alebo 20 %. V každom okne: SA+SLSQP (5 000 ohodnotení,
3 behy; pri tomto rozpočte nájde najlepšiu známu hodnotu takmer vždy) a dva baseline – 1/N
všetkých 30 aktív (mimo O3, len referencia) a priemer 2 000 náhodných prípustných portfólií.
Testy začínajú až v roku 2018, teda po všetkých dátach ladiacej inštancie.

    python scripts/experiment_windows.py    # results/m4_windows.csv, tabuľka, graf
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9})

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from portfolio.baselines import random_feasible  # noqa: E402
from portfolio.instance import load_window  # noqa: E402
from portfolio.methods import sa_slsqp  # noqa: E402
from portfolio.model import check, evaluate  # noqa: E402
from portfolio.universe import TRAIN_LENGTHS, WINDOW_TESTS  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"
BUDGET, RUNS, N_RANDOM = 5000, 3, 2000
CAPS = (0.30, 0.20)


def job(args):
    test, length, u = args
    inst = load_window(test, length).with_rules(wmax=u)
    rows = []
    for run in range(RUNS):
        res = sa_slsqp(inst, BUDGET, np.random.default_rng(700 + run))
        w = res["w"]
        assert not check(w, inst)
        tr, te = evaluate(w, inst, "train"), evaluate(w, inst, "test")
        rows.append({"test": f"{test[0]}–{test[1]}", "dĺžka": length, "u": u, "metóda": "SA+SLSQP",
                     "beh": run, "train_sharpe": tr["sharpe"], "test_sharpe": te["sharpe"],
                     "test_ann_return": te["ann_return"], "test_max_drawdown": te["max_drawdown"],
                     "n_eff": tr["n_eff"]})
    rng = np.random.default_rng(800)
    te_r = [evaluate(random_feasible(inst, rng), inst, "test")["sharpe"] for _ in range(N_RANDOM)]
    rows.append({"test": f"{test[0]}–{test[1]}", "dĺžka": length, "u": u, "metóda": "náhodné (priemer)",
                 "beh": 0, "test_sharpe": float(np.mean(te_r))})
    if u == CAPS[0]:
        eq = inst.available / inst.available.sum()
        e = evaluate(eq, inst, "test")
        rows.append({"test": f"{test[0]}–{test[1]}", "dĺžka": length, "u": np.nan, "metóda": "1/N",
                     "beh": 0, "test_sharpe": e["sharpe"], "test_ann_return": e["ann_return"],
                     "test_max_drawdown": e["max_drawdown"]})
    return rows


def main():
    for d in (RES, FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    jobs = [(t, L, u) for t in WINDOW_TESTS for L in TRAIN_LENGTHS for u in CAPS]
    with Pool() as pool:
        out = pool.map(job, jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv(RES / "m4_windows.csv", index=False)
    summary(df)


def summary(df):
    opt = df[df["metóda"] == "SA+SLSQP"].groupby(["test", "dĺžka", "u"]).mean(numeric_only=True).reset_index()
    rnd = df[df["metóda"] == "náhodné (priemer)"].set_index(["test", "dĺžka", "u"])["test_sharpe"]
    eq = df[df["metóda"] == "1/N"].set_index(["test", "dĺžka"])["test_sharpe"]
    opt["rand"] = [rnd[(t, L, u)] for t, L, u in zip(opt["test"], opt["dĺžka"], opt["u"])]
    opt["1/N"] = [eq[(t, L)] for t, L in zip(opt["test"], opt["dĺžka"])]
    rows = []
    for (L, u), g in opt.groupby(["dĺžka", "u"]):
        rows.append({"dĺžka": L, "u": u, "train": g["train_sharpe"].mean(), "test": g["test_sharpe"].mean(),
                     "test_min": g["test_sharpe"].min(), "rand": g["rand"].mean(), "1/N": g["1/N"].mean(),
                     "nad_rand": int((g["test_sharpe"] > g["rand"]).sum()),
                     "nad_1N": int((g["test_sharpe"] > g["1/N"]).sum()), "okná": len(g),
                     "n_eff": g["n_eff"].mean()})
    s = pd.DataFrame(rows)
    s.to_csv(RES / "m4_windows_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(opt.round(3).to_string(index=False))
        print(s.round(3).to_string(index=False))
    write_latex(s)
    plot(opt)


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$").replace(".", "{,}")


def write_latex(s):
    lines = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
             r"Dĺžka & $u$ & Sharpe opt. & Test & Test min. & $N_\text{eff}$ & $>$ náhodné & $>$ 1/N \\",
             r"\midrule"]
    for r in s.itertuples():
        lines.append(f"{r.dĺžka} r. & {r.u * 100:.0f}\\,\\% & {num(r.train)} & {num(r.test)} & "
                     f"{num(r.test_min)} & {num(r.n_eff, 1)} & {r.nad_rand}/{r.okná} & {r.nad_1N}/{r.okná}" + r" \\")
    r0 = s.iloc[0]
    lines += [r"\midrule", f"\\multicolumn{{3}}{{l}}{{baseline (priemer cez okná)}} & "
              f"\\multicolumn{{5}}{{l}}{{1/N: {num(s['1/N'].mean())}; náhodné prípustné: "
              f"{num(s[s['u'] == 0.30]['rand'].mean())} ($u=30\\,\\%$), "
              f"{num(s[s['u'] == 0.20]['rand'].mean())} ($u=20\\,\\%$)}}" + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "m4_windows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(opt):
    tests = sorted(opt["test"].unique())
    x = np.arange(len(tests))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, L in zip(axes, sorted(opt["dĺžka"].unique())):
        d = opt[opt["dĺžka"] == L].set_index(["test", "u"])
        ax.plot(x, [d.loc[(t, 0.30), "test_sharpe"] for t in tests], "o-", color="#8e44ad", label="SA+SLSQP, u = 30 %")
        ax.plot(x, [d.loc[(t, 0.20), "test_sharpe"] for t in tests], "s-", color="#e67e22", label="SA+SLSQP, u = 20 %")
        ax.plot(x, [d.loc[(t, 0.30), "rand"] for t in tests], "--", color="grey", label="náhodné prípustné (u = 30 %)")
        ax.plot(x, [d.loc[(t, 0.30), "1/N"] for t in tests], ":", color="#c0392b", lw=1.8, label="1/N (mimo O3)")
        ax.set_xticks(x, [t.replace("–", "–\n") for t in tests], fontsize=8)
        ax.set_title(f"optimalizačné obdobie {L} roky" if L < 5 else f"{L} rokov")
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Sharpe na teste")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "m4_windows.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
