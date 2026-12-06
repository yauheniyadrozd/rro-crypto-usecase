"""Metryki ryzyka (PnL, MDD, CVaR, Sortino) dla 20 scenariuszy rynkowych.

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 scenario_metrics.py

Wyniki: figures/scenario_metrics_results.csv oraz figures/scenario_metrics.{png,pdf}.
Używa wytrenowanych modeli PPO, a przy ich braku deterministycznego fallbacku.
"""

import csv
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle

figstyle.apply()

from crypto_explorer_pro.optimization import LOT_SIZE, build_params, solve
from crypto_explorer_pro.portfolio import Portfolio, Holding, COIN_IDS, LABELS
from crypto_explorer_pro.rl.data import build_asset_features
from crypto_explorer_pro.rl.policies import build_rebalance_timeline
from crypto_explorer_pro.indicators import max_drawdown, cvar, sortino_ratio

import scenarios as market

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

C_OK = figstyle.PASTEL["green"]
C_BAD = figstyle.PASTEL["red"]

_DISPLAY = {
    "Hossa (umiarkowana)": "Trend wzrostowy (umiarkowany)",
    "Silna hossa": "Silny trend wzrostowy",
    "Bessa": "Okres spadków",
    "Persistent bear": "Trwały okres spadków",
    "Persistent bull": "Trwały okres wzrostów",
    "Bessa + min_assets=3": "Okres spadków + min_assets=3",
}


def _display(name):
    out = _DISPLAY.get(name, name)
    out = out.replace("R_max", r"$R_{\max}$")
    out = out.replace("min_assets", r"$m_{\min}$")
    return out


def _simulate_equity(frames, portfolio, timeline):
    qty = {cid: portfolio.quantity(cid) for cid in COIN_IDS}
    cash = 0.0
    equity = []
    for t, day in enumerate(timeline):
        px = {cid: float(frames[cid]["price"].iloc[t]) for cid in COIN_IDS}
        total = sum(qty[cid] * px[cid] for cid in COIN_IDS) + cash
        equity.append(total)
        w = day["weights"]
        for i, cid in enumerate(COIN_IDS):
            delta = w[i] * total - qty[cid] * px[cid]
            if abs(delta) > 1e-9:
                qty[cid] += delta / px[cid]
                cash -= delta + abs(delta) * market.FEE_RATE
    final_px = {cid: float(frames[cid]["price"].iloc[-1]) for cid in COIN_IDS}
    final_value = sum(qty[cid] * final_px[cid] for cid in COIN_IDS) + cash
    return np.asarray(equity), final_value


def _run_with_equity(sc, models, seed, enabled=None):
    frames = market._generate_frames(sc, seed)
    ff = {cid: build_asset_features(frames[cid]) for cid in COIN_IDS}

    C = sc.get("C", 500.0)
    R = sc.get("R_max", 2.0)
    k = sc.get("k", 2)
    l = sc.get("l", 1)
    min_assets = sc.get("min_assets", 0)

    params = build_params(ff, COIN_IDS, labels=LABELS, t=market.SPLIT)
    res = solve(params["q"], params["w"], params["r"], params["a"],
                C, R, k, l, class_of=params["class_of"],
                min_assets=min_assets, labels=params["labels"])
    det, rob = res["deterministic"], res["robust"]

    if not det["feasible"] and not rob["feasible"]:
        return None
    x = rob["x"] if rob["feasible"] else det["x"]
    selected = rob["selected"] if rob["feasible"] else det["selected"]
    if not selected:
        return None

    split_px = {cid: float(ff[cid]["price"].iloc[market.SPLIT]) for cid in COIN_IDS}
    holdings = []
    for i, cid in enumerate(COIN_IDS):
        px = split_px[cid]
        qty = LOT_SIZE / px if (x[i] and px > 0) else 0.0
        holdings.append(Holding(cid, LABELS[cid], qty, px if px > 0 else 0.0))
    portfolio = Portfolio(holdings)

    ff_fwd = {cid: ff[cid].iloc[market.SPLIT:].reset_index(drop=True) for cid in COIN_IDS}
    timeline = build_rebalance_timeline(ff_fwd, portfolio, COIN_IDS,
                                        models=models, enabled=enabled)
    equity, final_value = _simulate_equity(ff_fwd, portfolio, timeline)

    pnl = final_value - portfolio.total_invested()
    eq = pd.Series(equity)
    ret = eq.pct_change().dropna()
    return {
        "name": sc["name"],
        "portfolio": selected,
        "pnl": float(pnl),
        "mdd": float(max_drawdown(eq)),
        "cvar": float(cvar(ret)),
        "sortino": float(sortino_ratio(ret)),
    }


def main():
    models = market.load_models()
    src = "modele PPO" if models else "fallback deterministyczny"
    print(f"RL: {src}\n")

    rows = []
    for i, sc in enumerate(market.SCENARIOS):
        r = _run_with_equity(sc, models, seed=i)
        if r is None:
            r = {"name": sc["name"], "portfolio": [], "pnl": None,
                 "mdd": None, "cvar": None, "sortino": None}
        rows.append(r)
        pnl = "—" if r["pnl"] is None else f"{r['pnl']:+.2f}"
        mdd = "—" if r["mdd"] is None else f"{r['mdd'] * 100:.1f}%"
        so = "—" if r["sortino"] is None else f"{r['sortino']:.3f}"
        print(f"{i + 1:2d}. {r['name'][:40]:40s} PnL={pnl:>9s} "
              f"MDD={mdd:>6s} Sortino={so}")

    csv_path = os.path.join(FIG_DIR, "scenario_metrics_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "portfolio", "pnl",
                                                "mdd", "cvar", "sortino"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"name": r["name"], "portfolio": ",".join(r["portfolio"]),
                             "pnl": r["pnl"], "mdd": r["mdd"],
                             "cvar": r["cvar"], "sortino": r["sortino"]})
    print(f"\nCSV: {csv_path}")

    fig = _plot(rows)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"scenario_metrics.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wykres: {path}")
    plt.close(fig)


def _plot(rows):
    names = [_display(r["name"]) for r in rows]
    mdd = [(r["mdd"] * 100 if r["mdd"] is not None else 0.0) for r in rows]
    sortino = [(r["sortino"] if r["sortino"] is not None else 0.0) for r in rows]
    colors = [C_OK if (r["pnl"] or 0) >= 0 else C_BAD for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 5.6))
    y = np.arange(len(names))[::-1]
    ax1.barh(y, mdd, height=0.6, color=colors)
    ax1.set_yticks(y, names, fontsize=6.5)
    ax1.set_xlabel("Maksymalne obsunięcie MDD [%]")
    ax1.grid(axis="y", visible=False)
    ax2.barh(y, sortino, height=0.6, color=colors)
    ax2.set_yticks(y, names, fontsize=6.5)
    ax2.set_xlabel("Wskaźnik Sortino")
    ax2.axvline(0, color="black", linewidth=0.7)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
