"""Analiza wrażliwości modelu odpornego: wpływ δ (skala macierzy 3×3)
oraz budżetów korekt k, l na wartość funkcji celu J i liczbę aktywów.

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 sensitivity.py

Wyniki: figures/sensitivity_results.csv oraz figures/sensitivity.{png,pdf}.
"""

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle

figstyle.apply()

from crypto_explorer_pro.optimization import (
    benchmark_base,
    solve_robust,
    COST_FACTORS,
    PROFIT_FACTORS,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

DELTAS = [0.0, 0.25, 0.5, 0.75, 1.0]
KS = [0, 1, 2, 3]
LS = [0, 1, 2]

C_LINES = [figstyle.PASTEL["rose"], figstyle.PASTEL["blue"],
           figstyle.PASTEL["amber"], figstyle.PASTEL["violet"]]


def scaled_factors(delta):
    return (1.0 + delta * (COST_FACTORS - 1.0),
            1.0 + delta * (PROFIT_FACTORS - 1.0))


def run_grid():
    b = benchmark_base()
    rows = []
    for d in DELTAS:
        cf, pf = scaled_factors(d)
        for k in KS:
            for l in LS:
                res = solve_robust(
                    b["q"], b["w"], b["r"], b["a"],
                    b["C"], b["R_max"], k, l,
                    class_of=b["class_of"],
                    cost_factors=cf, profit_factors=pf,
                    min_assets=0, labels=b["labels"],
                )
                rows.append({
                    "delta": d,
                    "k": k,
                    "l": l,
                    "J": res["objective"] if res["feasible"] else None,
                    "n_assets": int(sum(res["x"])) if res["feasible"] else None,
                    "feasible": res["feasible"],
                })
    return rows


def _summary(rows):
    print("Wrażliwość J / liczba aktywów (l = 1):")
    print(f"{'δ':>6} " + "".join(f"{'k=' + str(k):>16}" for k in KS))
    for d in DELTAS:
        line = f"{d:>6.2f} "
        for k in KS:
            r = next(x for x in rows if x["delta"] == d and x["k"] == k and x["l"] == 1)
            if r["feasible"]:
                line += f"{r['J']:>8.2f} ({r['n_assets']})  "
            else:
                line += f"{'—':>16}"
        print(line)
    print()
    print("Wpływ l przy δ=1 (domyślne macierze):")
    for l in LS:
        r = next(x for x in rows if x["delta"] == 1.0 and x["k"] == 2 and x["l"] == l)
        print(f"  l={l}: J={r['J'] if r['feasible'] else '—':>8} "
              f"n_assets={r['n_assets'] if r['feasible'] else '—'}")


def _plot(rows):
    def series(k):
        return [r for r in rows if r["k"] == k and r["l"] == 1]

    k0 = series(0)
    k1 = series(1)
    ds0 = [r["delta"] for r in k0]
    ds1 = [r["delta"] for r in k1]

    c0 = C_LINES[0]
    c1 = C_LINES[1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.4))
    ax1.plot(ds0, [r["J"] for r in k0], marker="o", markersize=4,
             linewidth=1.3, color=c0, label=r"$k=0$")
    ax1.plot(ds1, [r["J"] for r in k1], marker="o", markersize=4,
             linewidth=1.3, color=c1, label=r"$k \geq 1$")
    ax2.plot(ds0, [r["n_assets"] for r in k0], marker="o", markersize=4,
             linewidth=1.3, color=c0, drawstyle="steps-post")
    ax2.plot(ds1, [r["n_assets"] for r in k1], marker="o", markersize=4,
             linewidth=1.3, color=c1, drawstyle="steps-post")

    ax1.set_xlabel(r"Parametr niepewności $\delta$")
    ax1.set_ylabel(r"Funkcja celu $J_{\mathrm{rob}}$ (USD)")
    ax2.set_xlabel(r"Parametr niepewności $\delta$")
    ax2.set_ylabel("Liczba aktywów w portfelu")

    tick_labels = [f"{d:.2f}".replace(".", ",") for d in DELTAS]
    for ax in (ax1, ax2):
        ax.set_xticks(DELTAS)
        ax.set_xticklabels(tick_labels)

    ax2.set_yticks([4, 5])
    ax1.legend(loc="upper right")
    fig.tight_layout()
    return fig


def main():
    rows = run_grid()
    _summary(rows)

    csv_path = os.path.join(FIG_DIR, "sensitivity_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["delta", "k", "l", "J", "n_assets", "feasible"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\nCSV: {csv_path}")

    fig = _plot(rows)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"sensitivity.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wykres: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
