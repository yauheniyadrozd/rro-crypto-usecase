"""Porównanie zespołu 3 agentów z pojedynczym agentem (Realista/Pesymista).

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 agents_ablation.py

Wyniki: figures/agents_ablation_results.csv oraz figures/agents_ablation.{png,pdf}.
Sprawdza, czy ważenie zmiennością σ_t poprawia wynik względem pojedynczych
agentów na 20 scenariuszach rynkowych.
"""

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle

figstyle.apply()

import scenarios as market
from scenario_metrics import _run_with_equity

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

CONFIGS = {
    "zespół (3 agentów)": None,
    "tylko Realista": {"realist": True, "pessimist": False, "optimist": False},
    "tylko Pesymista": {"pessimist": True, "realist": False, "optimist": False},
}

C_TEAM = figstyle.PASTEL["rose"]
C_REAL = figstyle.PASTEL["blue"]
C_PESS = figstyle.PASTEL["gray"]


def main():
    models = market.load_models()
    src = "modele PPO" if models else "fallback deterministyczny"
    print(f"RL: {src}\n")

    results = {}
    for label, enabled in CONFIGS.items():
        pnl = []
        sortino = []
        for i, sc in enumerate(market.SCENARIOS):
            r = _run_with_equity(sc, models, seed=i, enabled=enabled)
            if r is not None and r["pnl"] is not None:
                pnl.append(r["pnl"])
                sortino.append(r["sortino"])
        results[label] = {
            "pnl_total": float(np.sum(pnl)),
            "pnl_mean": float(np.mean(pnl)) if pnl else None,
            "positive": sum(1 for p in pnl if p >= 0),
            "n": len(pnl),
            "sortino_mean": float(np.mean(sortino)) if sortino else None,
        }
        r = results[label]
        print(f"{label}: suma PnL={r['pnl_total']:+.2f} USD, "
              f"dodatni {r['positive']}/{r['n']}, "
              f"śr. Sortino={r['sortino_mean']:.3f}")

    csv_path = os.path.join(FIG_DIR, "agents_ablation_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["config", "pnl_total", "pnl_mean",
                                                "positive", "n", "sortino_mean"])
        writer.writeheader()
        for label, r in results.items():
            writer.writerow({"config": label, **r})
    print(f"\nCSV: {csv_path}")

    fig = _plot(results)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"agents_ablation.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wykres: {path}")
    plt.close(fig)


def _plot(results):
    labels = list(CONFIGS.keys())
    totals = [results[l]["pnl_total"] for l in labels]
    colors = [C_TEAM, C_REAL, C_PESS]

    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    bars = ax.bar(labels, totals, color=colors, width=0.55)
    ax.axhline(0, color="black", linewidth=0.7)
    n = next(iter(results.values()))["n"]
    ax.set_ylabel(f"Suma PnL ({n} scenariuszy z portfelem) [USD]")
    for b, t in zip(bars, totals):
        ax.text(b.get_x() + b.get_width() / 2, t + (2 if t >= 0 else -2),
                f"{t:+.1f}", ha="center", va="bottom" if t >= 0 else "top",
                fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
