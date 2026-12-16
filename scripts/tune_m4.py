"""M4: ladenie GA+SLSQP a citlivosť parametrov metód.

Časť A (ladenie, len ladiaca inštancia): podiel rozpočtu na doladenie podielov pomocou SLSQP
v GA+SLSQP, polish v {0,1; 0,2; 0,3; 0,4}, rozpočty 1 000 a 2 000, 10 behov. Zvolí sa hodnota
s najlepším priemerným poradím; tú používa run_final.py.

Časť B (citlivosť, hodnotiace inštancie I1–I3, len na zhodnotenie – nič sa podľa nej nevyberá):
GA (veľkosť populácie 10/20/50 x pravdepodobnosť mutácie 0,4/1,0) a SA+SLSQP (počiatočná
teplota 0,01/0,05/0,2), rozpočet 1 000, 10 behov.

    python scripts/tune_m4.py        # results/m4_tuning.csv, results/m4_sensitivity.csv, tabuľka
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from portfolio.instance import load_all  # noqa: E402
from portfolio.methods import genetic_algorithm, sa_slsqp  # noqa: E402
from portfolio.model import check  # noqa: E402

RES = ROOT / "results"
TAB = ROOT / "report" / "tables"
RUNS = 10
POLISH = [0.1, 0.2, 0.3, 0.4]
GA_GRID = [(p, m) for p in (10, 20, 50) for m in (0.4, 1.0)]
SA_GRID = [0.01, 0.05, 0.2]


def job(args):
    part, inst_name, method, params, budget, run = args
    inst = load_all()[inst_name]
    rng = np.random.default_rng(900 + run)
    if method == "GA+SLSQP":
        res = genetic_algorithm(inst, budget, rng, pop_size=20, p_mut=0.4, polish=params)
    elif method == "GA":
        res = genetic_algorithm(inst, budget, rng, pop_size=params[0], p_mut=params[1])
    else:
        res = sa_slsqp(inst, budget, rng, t0=params)
    assert not check(res["w"], inst)
    return {"časť": part, "inštancia": inst_name, "metóda": method, "parametre": str(params),
            "rozpočet": budget, "beh": run, "sharpe": res["f"]}


def main():
    jobs = [("A", "ladiaca", "GA+SLSQP", p, b, r) for p in POLISH for b in (1000, 2000) for r in range(RUNS)]
    for n in ("I1", "I2", "I3"):
        jobs += [("B", n, "GA", g, 1000, r) for g in GA_GRID for r in range(RUNS)]
        jobs += [("B", n, "SA+SLSQP", t, 1000, r) for t in SA_GRID for r in range(RUNS)]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(job, jobs, chunksize=4))

    a = df[df["časť"] == "A"]
    a.to_csv(RES / "m4_tuning.csv", index=False)
    mean = a.groupby(["rozpočet", "parametre"])["sharpe"].mean().unstack()
    rank = mean.rank(axis=1, ascending=False).mean()
    print("Ladenie GA+SLSQP (ladiaca, priemerný Sharpe):\n", mean.round(4).to_string())
    print("priemerné poradie:", rank.to_dict(), "-> zvolené polish =", rank.idxmin())

    b = df[df["časť"] == "B"]
    b.to_csv(RES / "m4_sensitivity.csv", index=False)
    s = b.groupby(["metóda", "parametre", "inštancia"], sort=False)["sharpe"].agg(["mean", "std"]).unstack()
    print("Citlivosť (I1–I3, 1 000 ohodnotení):\n", s.round(4).to_string())
    write_latex(b)


def num(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$").replace(".", "{,}")


def write_latex(b):
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Metóda & Nastavenie & I1 & I2 & I3 \\", r"\midrule"]
    for method, grid in (("GA", GA_GRID), ("SA+SLSQP", SA_GRID)):
        for g in grid:
            label = (f"populácia {g[0]}, mutácia {num(g[1], 1)}" if method == "GA"
                     else f"$T_0 = {num(g, 2)}$")
            if (method == "GA" and g == (20, 0.4)) or (method == "SA+SLSQP" and g == 0.01):
                label += " (zvolené)"
            cells = []
            for n in ("I1", "I2", "I3"):
                v = b[(b["metóda"] == method) & (b["parametre"] == str(g)) & (b["inštancia"] == n)]["sharpe"]
                cells.append(f"{num(v.mean())}\\,$\\pm$\\,{num(v.std())}")
            lines.append(f"{method} & {label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "m4_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
