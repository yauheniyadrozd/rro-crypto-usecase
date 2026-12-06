"""Test poza próbą na prawdziwych danych CoinGecko — porównanie dwóch okien.

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 out_of_sample.py

Uruchamia test dla dwóch okien testowych (3 i 6 miesięcy) i porównuje system
(model odporny + dzienne równoważenie 3 agentów PPO, opłata 0,1%) z trzema
strategiami: Buy & Hold BTC, 1/N oraz portfelem deterministycznym bez
równoważenia. Wyniki: figures/out_of_sample.csv oraz
figures/out_of_sample.{png,pdf}.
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

from crypto_explorer_pro.optimization import build_params, solve
from crypto_explorer_pro.portfolio import Portfolio, Holding, COIN_IDS, LABELS
from crypto_explorer_pro.rl.data import load_cached_dataset
from crypto_explorer_pro.rl.policies import build_rebalance_timeline
from crypto_explorer_pro.rl.agents import load_agents
from crypto_explorer_pro.indicators import max_drawdown, sortino_ratio

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

CACHE_DIR = "data_cache"
DAYS = 365
FEE = 0.001
C = 1000.0
R_MAX = 2.0
K = 2
L = 1
MIN_ASSETS = 3

WINDOWS = [
    ("3m", 276, "models_3m"),
    ("6m", 186, "models"),
]

STRATEGY_ORDER = [
    "System (odporny + RL)",
    "Buy & Hold BTC",
    "1/N (12 aktywów)",
    "Deterministyczny (bez rebalansu)",
]

COLORS = {
    "System (odporny + RL)": figstyle.PASTEL["rose"],
    "Buy & Hold BTC": figstyle.PASTEL["amber"],
    "1/N (12 aktywów)": figstyle.PASTEL["blue"],
    "Deterministyczny (bez rebalansu)": figstyle.PASTEL["gray"],
}


def _index_metrics(equity):
    eq = pd.Series(equity)
    ret = eq.pct_change().dropna()
    return {
        "pnl": float(eq.iloc[-1] / eq.iloc[0] - 1.0),
        "mdd": float(max_drawdown(eq)),
        "sortino": float(sortino_ratio(ret)),
    }


def _simulate_hold(qty, test_frames, cash=0.0):
    prices = {c: test_frames[c]["price"].to_numpy() for c in COIN_IDS}
    n = min(len(prices[c]) for c in COIN_IDS)
    equity = []
    for t in range(n):
        equity.append(sum(qty[c] * prices[c][t] for c in COIN_IDS) + cash)
    return np.asarray(equity)


def _simulate_rl(qty, test_frames, timeline):
    prices = {c: test_frames[c]["price"].to_numpy() for c in COIN_IDS}
    cash = 0.0
    equity = []
    for t, day in enumerate(timeline):
        total = sum(qty[c] * prices[c][t] for c in COIN_IDS) + cash
        equity.append(total)
        w = day["weights"]
        for i, cid in enumerate(COIN_IDS):
            delta = w[i] * total - qty[cid] * prices[cid][t]
            if abs(delta) > 1e-9:
                qty[cid] += delta / prices[cid][t]
                cash -= delta + abs(delta) * FEE
    return np.asarray(equity)


def _starting_weights(selected, split_px, v0):
    qty = {cid: 0.0 for cid in COIN_IDS}
    n = len(selected)
    for cid in selected:
        qty[cid] = (v0 / n) / split_px[cid]
    return qty


def _run_window(train_days, models_dir):
    frames = load_cached_dataset(CACHE_DIR, COIN_IDS, DAYS)
    train_frames = {c: df.iloc[:train_days].reset_index(drop=True) for c, df in frames.items()}
    test_frames = {c: df.iloc[train_days:].reset_index(drop=True) for c, df in frames.items()}
    split_px = {c: float(test_frames[c]["price"].iloc[0]) for c in COIN_IDS}
    start = test_frames[COIN_IDS[0]]["timestamp"].iloc[0].date()
    end = test_frames[COIN_IDS[0]]["timestamp"].iloc[-1].date()

    params = build_params(train_frames, COIN_IDS, labels=LABELS, t=-1)
    res = solve(params["q"], params["w"], params["r"], params["a"],
                C, R_MAX, K, L, class_of=params["class_of"],
                min_assets=MIN_ASSETS, labels=params["labels"])
    det, rob = res["deterministic"], res["robust"]
    x_rob = rob["x"] if rob["feasible"] else (det["x"] if det["feasible"] else None)
    selected_ids = [cid for i, cid in enumerate(COIN_IDS) if x_rob and x_rob[i]]
    x_det = det["x"] if det["feasible"] else None
    selected_det_ids = [cid for i, cid in enumerate(COIN_IDS) if x_det and x_det[i]]

    models = load_agents(models_dir)
    v0 = 1000.0
    strategies = {}

    if selected_ids:
        qty = _starting_weights(selected_ids, split_px, v0)
        portfolio = Portfolio([Holding(c, LABELS[c], qty[c], split_px[c])
                               for c in COIN_IDS if qty[c] > 0])
        timeline = build_rebalance_timeline(test_frames, portfolio, COIN_IDS, models=models)
        strategies["System (odporny + RL)"] = _simulate_rl(qty, test_frames, timeline)

    qty_btc = {c: 0.0 for c in COIN_IDS}
    qty_btc["bitcoin"] = v0 / split_px["bitcoin"]
    strategies["Buy & Hold BTC"] = _simulate_hold(qty_btc, test_frames)

    qty_1n = {c: (v0 / len(COIN_IDS)) / split_px[c] for c in COIN_IDS}
    strategies["1/N (12 aktywów)"] = _simulate_hold(qty_1n, test_frames)

    if selected_det_ids:
        qty_det = _starting_weights(selected_det_ids, split_px, v0)
        strategies["Deterministyczny (bez rebalansu)"] = _simulate_hold(qty_det, test_frames)

    return {
        "strategies": strategies,
        "dates": test_frames[COIN_IDS[0]]["timestamp"].to_numpy(),
        "start": start,
        "end": end,
        "selected_rob": selected_ids,
        "selected_det": selected_det_ids,
    }


def main():
    results = {}
    metrics = {}
    for label, train_days, models_dir in WINDOWS:
        w = _run_window(train_days, models_dir)
        results[label] = w
        metrics[label] = {name: _index_metrics(eq) for name, eq in w["strategies"].items()}
        print(f"[{label}] test {w['start']} .. {w['end']} ({len(w['dates'])} dni); "
              f"odporny: {', '.join(w['selected_rob']) or 'gotówka'}")
        for name in STRATEGY_ORDER:
            m = metrics[label].get(name)
            if m is None:
                continue
            print(f"    {name:28s} PnL={m['pnl']*100:+6.2f}%  MDD={m['mdd']*100:5.2f}%  "
                  f"Sortino={m['sortino']:+.3f}")

    csv_path = os.path.join(FIG_DIR, "out_of_sample.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["strategy"] +
                        [f"{metric}_{label}" for label, _, _ in WINDOWS
                         for metric in ("pnl", "mdd", "sortino")])
        for name in STRATEGY_ORDER:
            row = [name]
            for label, _, _ in WINDOWS:
                m = metrics[label].get(name)
                row += [m["pnl"], m["mdd"], m["sortino"]] if m else [None, None, None]
            writer.writerow(row)
    print(f"\nCSV: {csv_path}")

    fig = _plot(results)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"out_of_sample.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wykres: {path}")
    plt.close(fig)


def _plot(results):
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(6.7, 3.6), sharey=True)
    for ax, (label, _, _) in zip(axes, WINDOWS):
        w = results[label]
        dates = w["dates"]
        for name in STRATEGY_ORDER:
            equity = w["strategies"].get(name)
            if equity is None:
                continue
            idx = equity / equity[0]
            ax.plot(dates[:len(idx)], idx, linewidth=1.3, color=COLORS[name], label=name)
        ax.axhline(1.0, color="black", linewidth=0.7, linestyle=":")
        ax.set_title(f"{label} ({w['start']} .. {w['end']})", fontsize=9)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("Wartość portfela (indeks, 1 = start)")
    handles = [plt.Line2D([], [], color=COLORS[n], label=n) for n in STRATEGY_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


if __name__ == "__main__":
    main()
