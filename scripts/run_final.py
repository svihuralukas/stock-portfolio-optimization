"""M4 (finálne porovnanie): baseline a vlastné metódy pri malých rozpočtoch.

V M3 skončili pri 5 000 aj 20 000 ohodnoteniach všetky rozumné metódy takmer v tom istom portfóliu,
preto finálne porovnanie robíme pri menších rozpočtoch, kde sa metódy líšia, a pridávame väčšiu
inštanciu (37 aktív). Metódy (rovnaký Evaluator, výsledok vždy prípustný):
  * náhodné prehľadávanie a lokálne prehľadávanie (baseline z M2),
  * GA s priamou reprezentáciou a opravou,
  * GA+SLSQP (posledných 10 % rozpočtu doladí podiely najlepších jedincov, scripts/tune_m4.py;
    ak sú doladené všetky rôzne množiny skôr, zvyšok rozpočtu ostane nevyužitý),
  * hybrid SA+SLSQP.
Rozpočty 500, 1 000, 2 000 a 5 000 ohodnotení, 30 behov s pevnými seedmi. Najlepšia známa hodnota
(BKV) je maximum zo všetkých behov tohto experimentu, z M3 (20 000 ohodnotení) a z 5 behov SA+SLSQP
s 20 000 ohodnoteniami na väčšej inštancii.

    python scripts/run_final.py            # results/m4_*.csv/.npz, tabuľky, grafy
    python scripts/run_final.py --report   # iba tabuľky, grafy a súhrny z uložených výsledkov
                                           # (aj results/m4_link.csv: súvis optimalizácie a testu)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9})

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from portfolio.baselines import random_feasible  # noqa: E402
from portfolio.instance import load_all, load_big  # noqa: E402
from portfolio.methods import genetic_algorithm, sa_slsqp  # noqa: E402
from portfolio.model import Evaluator, check, evaluate  # noqa: E402
from run_methods import local_search, random_search  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"
BUDGETS = [500, 1000, 2000, 5000]
RUNS = 30
GA_PARAMS = dict(pop_size=20, p_mut=0.4)          # z ladenia v M3
POLISH = 0.1                                      # z ladenia v M4 (scripts/tune_m4.py)
SA_PARAMS = dict(t0=0.01, maxiter=50)
METHODS = ["náhodné prehľadávanie", "lokálne prehľadávanie", "GA", "GA+SLSQP", "SA+SLSQP"]
SEED0 = {"náhodné prehľadávanie": 1100, "lokálne prehľadávanie": 1200, "GA": 1300,
         "GA+SLSQP": 1400, "SA+SLSQP": 1500}
SHORT = {"náhodné prehľadávanie": "náhodné preh.", "lokálne prehľadávanie": "lokálne preh.",
         "GA": "GA", "GA+SLSQP": "GA+SLSQP", "SA+SLSQP": "SA+SLSQP"}
COLORS = {"náhodné prehľadávanie": "#2980b9", "lokálne prehľadávanie": "#27ae60",
          "GA": "#e67e22", "GA+SLSQP": "#c0392b", "SA+SLSQP": "#8e44ad"}
BKV_TOL_PCT = 0.001


def instances():
    out = load_all()
    big = load_big()
    out[big.name] = big
    return out


def run_one(args):
    name, method, budget, run = args
    inst = instances()[name]
    rng = np.random.default_rng(SEED0.get(method, 1600) + run)
    trace = np.full(budget, np.nan)
    t0 = time.perf_counter()
    if method == "náhodné prehľadávanie":
        res = random_search(inst, budget, rng, trace)
    elif method == "lokálne prehľadávanie":
        res = local_search(inst, budget, rng, trace)
    elif method == "GA":
        res = genetic_algorithm(inst, budget, rng, trace=trace, **GA_PARAMS)
    elif method == "GA+SLSQP":
        res = genetic_algorithm(inst, budget, rng, trace=trace, polish=POLISH, **GA_PARAMS)
    else:
        res = sa_slsqp(inst, budget, rng, trace=trace, **SA_PARAMS)
    seconds = time.perf_counter() - t0
    w = res["w"]
    errors = check(w, inst)
    tr, te = evaluate(w, inst, "train"), evaluate(w, inst, "test")
    row = {"inštancia": name, "metóda": method, "rozpočet": budget, "beh": run,
           "seed": SEED0.get(method, 1600) + run, "ohodnotenia": res["evals"], "čas_s": seconds,
           "prípustné": not errors, "train_sharpe": tr["sharpe"], "test_sharpe": te["sharpe"],
           "test_ann_return": te["ann_return"], "test_ann_vol": te["ann_vol"],
           "test_max_drawdown": te["max_drawdown"], "test_final_value": te["final_value"],
           "n_assets": tr["n_assets"], "n_eff": tr["n_eff"],
           "aktíva": " ".join(f"{inst.assets[i]}:{w[i]:.3f}" for i in np.flatnonzero(w > 0))}
    trace[~np.isfinite(trace)] = np.nan
    trace[:] = pd.Series(trace).ffill().to_numpy()
    return row, trace


def main():
    for d in (RES, FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    names = list(instances())
    if "--report" not in sys.argv:
        compute(names)
    report(names)


def compute(names):
    jobs = [(n, m, b, r) for n in names for b in BUDGETS for m in METHODS for r in range(RUNS)]
    extra = [(names[-1], "SA+SLSQP (BKV)", 20000, r) for r in range(5)]
    t0 = time.perf_counter()
    with Pool() as pool:
        out = pool.map(run_one, jobs + extra, chunksize=4)
    print(f"spolu {time.perf_counter() - t0:.0f} s")
    rows = [r for r, _ in out]
    runs = pd.DataFrame(rows[:len(jobs)])
    assert runs["prípustné"].all(), "niektorý výsledok je neprípustný"
    runs.to_csv(RES / "m4_runs.csv", index=False)
    pd.DataFrame(rows[len(jobs):]).to_csv(RES / "m4_bkv_runs.csv", index=False)
    traces = {}
    for j, (_, tr) in zip(jobs, out):
        if j[2] == BUDGETS[-1]:
            traces.setdefault(f"{j[0]}|{j[1]}", []).append(tr)
    np.savez_compressed(RES / "m4_traces.npz", **{k: np.array(v, dtype=np.float32) for k, v in traces.items()})


def bkv_values(runs):
    bkv = runs.groupby("inštancia")["train_sharpe"].max()
    m3 = pd.read_csv(RES / "m3_bkv.csv", index_col=0)["bkv_sharpe"]
    extra = pd.read_csv(RES / "m4_bkv_runs.csv").groupby("inštancia")["train_sharpe"].max()
    for s in (m3, extra):
        for k, v in s.items():
            if k in bkv.index:
                bkv[k] = max(bkv[k], v)
    return bkv


def baselines(names):
    """1/N a priemer 10 000 náhodných prípustných portfólií (pre väčšiu inštanciu ich počítame tu)."""
    base = pd.read_csv(RES / "baselines.csv")
    out = {}
    for n in names:
        b = base[base["inštancia"] == n].set_index("metóda")
        if len(b):
            out[n] = {"rand": b.loc["náhodné prípustné (priemer)", "test_sharpe"],
                      "rand_train": b.loc["náhodné prípustné (priemer)", "train_sharpe"],
                      "1/N": b.loc["1/N všetkých 30 (mimo O3)", "test_sharpe"]}
    big = instances()[names[-1]]
    rng = np.random.default_rng(0)
    ws = [random_feasible(big, rng) for _ in range(10000)]
    eq = big.available / big.available.sum()
    out[big.name] = {"rand": np.mean([evaluate(w, big, "test")["sharpe"] for w in ws]),
                     "rand_train": np.mean([evaluate(w, big, "train")["sharpe"] for w in ws]),
                     "1/N": evaluate(eq, big, "test")["sharpe"]}
    pd.DataFrame(out).T.to_csv(RES / "m4_baselines.csv")
    return out


def report(names):
    runs = pd.read_csv(RES / "m4_runs.csv")
    bkv = bkv_values(runs)
    pd.Series(bkv, name="bkv_sharpe").to_csv(RES / "m4_bkv.csv")
    runs["gap_pct"] = 100 * (bkv[runs["inštancia"]].to_numpy() - runs["train_sharpe"]) / bkv[runs["inštancia"]].to_numpy()
    runs["našiel_bkv"] = runs["gap_pct"] < BKV_TOL_PCT
    g = runs.groupby(["inštancia", "rozpočet", "metóda"], sort=False)
    s = g.agg(train_mean=("train_sharpe", "mean"), train_sd=("train_sharpe", "std"),
              gap_mean=("gap_pct", "mean"), gap_median=("gap_pct", "median"), gap_max=("gap_pct", "max"),
              bkv_share=("našiel_bkv", "mean"), test_mean=("test_sharpe", "mean"),
              test_sd=("test_sharpe", "std"), test_return=("test_ann_return", "mean"),
              test_final=("test_final_value", "mean"), n_eff=("n_eff", "mean"),
              distinct=("aktíva", "nunique"), time_mean=("čas_s", "mean")).reset_index()
    s.to_csv(RES / "m4_summary.csv", index=False)
    ranks = mean_ranks(runs, names)
    ranks.to_csv(RES / "m4_ranks.csv")
    tests = stat_tests(runs)
    tests.to_csv(RES / "m4_tests.csv", index=False)
    link = bkv_test_link(runs, names)
    link.to_csv(RES / "m4_link.csv")
    base = baselines(names)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(s.round(4).to_string(index=False))
        print("Priemerné poradie (podľa priemerného Sharpe, cez inštancie):\n", ranks.round(2).to_string())
        print(tests.round(5).to_string(index=False))
        print("Súvis optimalizácie a testu:\n", link.round(3).to_string())
    write_gap_table(s, names)
    write_short_table(s, ranks, names)
    write_test_table(s, base, names)
    plot_gap(s, names)
    plot_test(runs, base, names)
    plot_convergence(bkv, names)


def mean_ranks(runs, names):
    """Poradie metód podľa priemerného Sharpe na každej hodnotiacej inštancii, priemer cez inštancie."""
    ev = [n for n in names if n != "ladiaca"]
    m = runs[runs["inštancia"].isin(ev)].groupby(["rozpočet", "inštancia", "metóda"])["train_sharpe"].mean()
    r = m.groupby(level=[0, 1]).rank(ascending=False).groupby(level=[0, 2]).mean().unstack()
    return r[METHODS]


def bkv_test_link(runs, names):
    """Súvisí lepšia optimalizácia s lepším testom? (otázka z hodnotenia M3)

    Spearmanova korelácia Sharpe na optimalizačnom a testovacom období cez všetky behy inštancie
    a priemerný Sharpe na teste pre behy, ktoré našli BKV, oproti ostatným behom metód, ktoré BKV
    nájsť môžu (všetky okrem náhodného prehľadávania)."""
    out = {}
    for n in names:
        r = runs[runs["inštancia"] == n]
        o = r[r["metóda"] != "náhodné prehľadávanie"]
        hit = o["našiel_bkv"]
        out[n] = {"spearman_train_test": r["train_sharpe"].corr(r["test_sharpe"], method="spearman"),
                  "behov_s_bkv": int(hit.sum()), "test_s_bkv": o.loc[hit, "test_sharpe"].mean(),
                  "behov_bez_bkv": int((~hit).sum()), "test_bez_bkv": o.loc[~hit, "test_sharpe"].mean()}
    return pd.DataFrame(out).T


def stat_tests(runs):
    """Mann–Whitney (nezávislé behy) na Sharpe, Holmova korekcia cez všetky porovnania."""
    pairs = [("GA+SLSQP", "GA"), ("GA+SLSQP", "SA+SLSQP"), ("GA", "SA+SLSQP"),
             ("GA+SLSQP", "lokálne prehľadávanie"), ("SA+SLSQP", "lokálne prehľadávanie")]
    rows = []
    for (name, budget), part in runs.groupby(["inštancia", "rozpočet"], sort=False):
        val = {m: part[part["metóda"] == m]["train_sharpe"].to_numpy() for m in METHODS}
        for a, b in pairs:
            if np.ptp(np.concatenate([val[a], val[b]])) < 1e-12:
                p = 1.0
            else:
                p = mannwhitneyu(val[a], val[b], alternative="two-sided").pvalue
            rows.append({"inštancia": name, "rozpočet": budget, "A": a, "B": b,
                         "priemer_A": val[a].mean(), "priemer_B": val[b].mean(), "p": p})
    df = pd.DataFrame(rows)
    order = np.argsort(df["p"].to_numpy())
    m = len(df)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * df["p"].iloc[i]))
        adj[i] = running
    df["p_holm"] = adj
    return df


def num(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$").replace(".", "{,}")


def write_gap_table(s, names):
    """Odstup od BKV v % (priemer cez 30 behov) a podiel behov, ktoré BKV našli."""
    lines = [r"\begin{tabular}{@{}ll" + "r" * len(BUDGETS) + "@{}}", r"\toprule",
             r"Inšt. & Metóda & " + " & ".join(f"{b:,}".replace(",", r"\,") for b in BUDGETS) + r" \\"]
    for n in names:
        lines.append(r"\midrule")
        best = {b: s[(s["inštancia"] == n) & (s["rozpočet"] == b)]["gap_mean"].min() for b in BUDGETS}
        for k, m in enumerate(METHODS):
            cells = []
            for b in BUDGETS:
                r = s[(s["inštancia"] == n) & (s["rozpočet"] == b) & (s["metóda"] == m)].iloc[0]
                txt = num(r.gap_mean, 2) if r.gap_mean >= 0.005 else "0"
                if abs(r.gap_mean - best[b]) < 1e-9:
                    txt = r"\textbf{" + txt + "}"
                cells.append(txt)
            label = ("ladiaca" if n == "ladiaca" else n) if k == 0 else ""
            lines.append(f"{label} & {SHORT[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "m4_gap.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_short_table(s, ranks, names):
    """Súhrn pre správu: priemerný odstup od BKV cez hodnotiace inštancie (bez ladiacej), priemerné
    poradie metódy (z 5) a podiel behov s BKV pri najväčšom rozpočte."""
    ev = [n for n in names if n != "ladiaca"]
    e = s[s["inštancia"].isin(ev)]
    gap = e.groupby(["metóda", "rozpočet"])["gap_mean"].mean().unstack()
    hit = e[e["rozpočet"] == BUDGETS[-1]].groupby("metóda")["bkv_share"].agg(["min", "max"])
    lines = [r"\begin{tabular}{@{}l" + "r" * len(BUDGETS) + "r@{}}", r"\toprule",
             r"Metóda & " + " & ".join(f"{b:,}".replace(",", r"\,") for b in BUDGETS)
             + r" & BKV pri " + f"{BUDGETS[-1]:,}".replace(",", r"\,") + r" \\", r"\midrule"]
    for m in METHODS:
        cells = []
        for b in BUDGETS:
            show = (lambda g: num(g, 2) if g >= 0.005 else "0")
            txt = show(gap.loc[m, b]) + f" ({ranks.loc[b, m]:g})".replace(".", "{,}")
            if show(gap.loc[m, b]) == show(gap[b].min()):
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        lo, hi = 100 * hit.loc[m, "min"], 100 * hit.loc[m, "max"]
        cells.append(f"{lo:.0f}--{hi:.0f}\\,\\%" if round(lo) != round(hi) else f"{lo:.0f}\\,\\%")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "m4_short.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_test_table(s, base, names):
    """Testovacie obdobie pri 5 000 ohodnoteniach: Sharpe, ročný výnos, konečná suma; baseline."""
    b5 = s[s["rozpočet"] == BUDGETS[-1]]
    lines = [r"\begin{tabular}{@{}l" + "r" * (2 + len(METHODS)) + "@{}}", r"\toprule",
             r"Inšt. & 1/N & náhodné & " + " & ".join(SHORT[m] for m in METHODS) + r" \\", r"\midrule"]
    for n in names:
        cells = [num(base[n]["1/N"], 2), num(base[n]["rand"], 2)]
        for m in METHODS:
            r = b5[(b5["inštancia"] == n) & (b5["metóda"] == m)].iloc[0]
            cells.append(num(r.test_mean, 2))
        lines.append(f"{n} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "m4_test.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_gap(s, names):
    """Priemerný odstup od BKV; nulový odstup (všetky behy v BKV) je kvôli log. osi zobrazený ako 1e-4 %."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, n in zip(axes.ravel(), names):
        for m in METHODS:
            d = s[(s["inštancia"] == n) & (s["metóda"] == m)].sort_values("rozpočet")
            ax.plot(d["rozpočet"], d["gap_mean"].clip(lower=1e-4), marker="o", color=COLORS[m], label=m)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title("ladiaca inštancia" if n == "ladiaca" else n)
        ax.grid(alpha=0.3, which="major")
    for ax in axes[1]:
        ax.set_xlabel("rozpočet (ohodnotenia)")
    for ax in axes[:, 0]:
        ax.set_ylabel("odstup od BKV [%]")
    axes[1, 2].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(h, l, loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "m4_gap.png", dpi=200)
    plt.close(fig)


def plot_test(runs, base, names):
    part = runs[runs["rozpočet"] == BUDGETS[-1]]
    labels = ["náhodné\nprehľ.", "lokálne\nprehľ.", "GA", "GA+\nSLSQP", "SA+\nSLSQP"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4))
    jit = np.random.default_rng(0)
    for ax, n in zip(axes.ravel(), names):
        d = part[part["inštancia"] == n]
        data = [d[d["metóda"] == m]["test_sharpe"].to_numpy() for m in METHODS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "lw": 1.5})
        for patch, m in zip(bp["boxes"], METHODS):
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.35)
            patch.set_edgecolor(COLORS[m])
        for k, (vals, m) in enumerate(zip(data, METHODS), start=1):
            ax.scatter(k + jit.uniform(-0.12, 0.12, len(vals)), vals, s=12, color=COLORS[m],
                       edgecolor="white", linewidth=0.4, zorder=3)
        ax.axhline(base[n]["rand"], color="grey", ls="--", lw=1.2, label="priemer náhodných prípustných")
        ax.axhline(base[n]["1/N"], color="#c0392b", ls=":", lw=1.6, label="1/N (mimo O3)")
        ax.set_xticks(range(1, len(METHODS) + 1), labels, fontsize=8)
        ax.set_title("ladiaca inštancia" if n == "ladiaca" else n)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sharpe na teste")
    axes[1, 2].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(h, l, loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "m4_test.png", dpi=200)
    plt.close(fig)


def plot_convergence(bkv, names):
    z = np.load(RES / "m4_traces.npz")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    x = np.arange(1, BUDGETS[-1] + 1)
    for ax, n in zip(axes.ravel(), names):
        for m in METHODS:
            arr = z[f"{n}|{m}"]
            gap = 100 * (bkv[n] - arr) / bkv[n]
            ax.plot(x, np.nanmedian(gap, 0), color=COLORS[m], label=m)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(bottom=0)
        ax.set_title("ladiaca inštancia" if n == "ladiaca" else n)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("počet ohodnotení")
    for ax in axes[:, 0]:
        ax.set_ylabel("medián odstupu od BKV [%]")
    axes[1, 2].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(h, l, loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "m4_convergence.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
