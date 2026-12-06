"""Generuje wykresy wyników (optymalizacja + agenci RL) do pracy dyplomowej.

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 make_figures.py

Pliki trafiają do crypto_explorer_pro/figures/ (PDF wektorowy + PNG podgląd)
oraz figures/results.json z surowymi liczbami.
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle

from crypto_explorer_pro.optimization import (
    LOT_SIZE,
    build_params,
    solve,
    run_stress_scenarios,
)
from crypto_explorer_pro.portfolio import Portfolio, Holding, COIN_IDS, LABELS
from crypto_explorer_pro.rl.data import build_asset_features
from crypto_explorer_pro.rl.policies import build_rebalance_timeline
import scenarios as market_scenarios

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

# Paleta (stonowana, druk- i daltonizm-friendly).
C_DET = figstyle.PASTEL["gray"]    # deterministyczny (szary)
C_OK = figstyle.PASTEL["green"]    # działa / dodatni PnL
C_BAD = figstyle.PASTEL["red"]     # nie działa / ujemny PnL
C_CASH = figstyle.PASTEL["amber"]  # gotówka (portfel pusty)
C_INF = figstyle.PASTEL["violet"]  # brak rozwiązania
C_BULL = figstyle.PASTEL["blue"]   # hossa
C_BEAR = figstyle.PASTEL["red"]    # bessa
C_FLAT = figstyle.PASTEL["gray"]   # gotówka (flat)

figstyle.apply()


def _stress_verdict(r):
    rob, det = r["robust"], r["deterministic"]
    if rob["feasible"] and rob["selected"]:
        return "portfolio"
    if rob["feasible"] or det["feasible"]:
        return "gotówka"
    return "brak rozwiązania"


def _f(value):
    return None if value is None else float(value)


_DISPLAY_NAME = {
    "Hossa (umiarkowana)": "Trend wzrostowy (umiarkowany)",
    "Silna hossa": "Silny trend wzrostowy",
    "Bessa": "Okres spadków",
    "Persistent bear": "Trwały okres spadków",
    "Persistent bull": "Trwały okres wzrostów",
    "Bessa + min_assets=3": "Okres spadków + min_assets=3",
}


def _display(name: str) -> str:
    out = _DISPLAY_NAME.get(name, name)
    out = out.replace("R_max", r"$R_{\max}$")
    out = out.replace("min_assets", r"$m_{\min}$")
    return out


def collect_stress():
    rows = []
    for r in run_stress_scenarios():
        det, rob = r["deterministic"], r["robust"]
        rows.append({
            "name": r["name"],
            "J_det": _f(det["objective"]),
            "J_robust": _f(rob["objective"]),
            "K": _f(rob["K"]) if rob["feasible"] else None,
            "det_selected": list(det["selected"]),
            "rob_selected": list(rob["selected"]),
            "verdict": _stress_verdict(r),
        })
    return rows


def collect_market():
    models = market_scenarios.load_models()
    rows = []
    for r in market_scenarios.run_all(models):
        rows.append({
            "name": r["name"],
            "desc": r["desc"],
            "opt": r["opt"],
            "portfolio": list(r["portfolio"] or []),
            "pnl": _f(r["pnl"]),
            "volatility": _f(r["volatility"]),
            "works": bool(r["works"]),
        })
    return rows


def equity_path(sc, seed, models=None):
    frames = market_scenarios._generate_frames(sc, seed)
    ff = {cid: build_asset_features(frames[cid]) for cid in COIN_IDS}

    C = sc.get("C", 500.0)
    R = sc.get("R_max", 2.0)
    k = sc.get("k", 2)
    l = sc.get("l", 1)
    min_assets = sc.get("min_assets", 0)

    params = build_params(ff, COIN_IDS, labels=LABELS, t=market_scenarios.SPLIT)
    res = solve(params["q"], params["w"], params["r"], params["a"],
                C, R, k, l, class_of=params["class_of"],
                min_assets=min_assets, labels=params["labels"])
    det, rob = res["deterministic"], res["robust"]
    if not det["feasible"] and not rob["feasible"]:
        return None, "brak rozwiązania"
    x = rob["x"] if rob["feasible"] else det["x"]
    selected = rob["selected"] if rob["feasible"] else det["selected"]
    if not selected:
        return None, "gotówka"

    split_px = {cid: float(ff[cid]["price"].iloc[market_scenarios.SPLIT]) for cid in COIN_IDS}
    holdings = []
    for i, cid in enumerate(COIN_IDS):
        px = split_px[cid]
        qty = LOT_SIZE / px if (x[i] and px > 0) else 0.0
        holdings.append(Holding(cid, LABELS[cid], qty, px if px > 0 else 0.0))
    portfolio = Portfolio(holdings)

    ff_fwd = {cid: ff[cid].iloc[market_scenarios.SPLIT:].reset_index(drop=True)
              for cid in COIN_IDS}
    timeline = build_rebalance_timeline(ff_fwd, portfolio, COIN_IDS, models=models)

    qty = {cid: portfolio.quantity(cid) for cid in COIN_IDS}
    cash = 0.0
    equity = []
    for t, day in enumerate(timeline):
        px = {cid: float(ff_fwd[cid]["price"].iloc[t]) for cid in COIN_IDS}
        total = sum(qty[cid] * px[cid] for cid in COIN_IDS) + cash
        equity.append(total)
        w = day["weights"]
        for i, cid in enumerate(COIN_IDS):
            delta = w[i] * total - qty[cid] * px[cid]
            if abs(delta) > 1e-9:
                qty[cid] += delta / px[cid]
                cash -= delta + abs(delta) * market_scenarios.FEE_RATE
    final_px = {cid: float(ff_fwd[cid]["price"].iloc[-1]) for cid in COIN_IDS}
    equity.append(sum(qty[cid] * final_px[cid] for cid in COIN_IDS) + cash)
    return np.asarray(equity), None


def fig_optimization(stress):
    names = [_display(s["name"]) for s in stress]
    y = np.arange(len(names))[::-1]
    jd = [s["J_det"] if s["J_det"] is not None else 0.0 for s in stress]
    jr = [s["J_robust"] if s["J_robust"] is not None else 0.0 for s in stress]
    colors = {"portfolio": C_OK, "gotówka": C_CASH, "brak rozwiązania": C_INF}

    h = 0.38
    fig, ax = plt.subplots(figsize=(6.7, 6.2))
    ax.barh(y + h / 2, jd, height=h, color=C_DET, label=r"$J_{\mathrm{det}}$ (deterministyczny)")
    bars = ax.barh(y - h / 2, jr, height=h,
                   color=[colors[s["verdict"]] for s in stress],
                   label=r"$J_{\mathrm{rob}}$ (odporny)")
    ax.set_yticks(y, names, fontsize=7.5)
    ax.set_xlabel("Wartość funkcji celu $J$ (USD)")
    ax.axvline(0, color="black", linewidth=0.7)
    ax.grid(axis="y", visible=False)

    for yi, s in zip(y, stress):
        if s["J_robust"] is None:
            ax.text(0, yi - h / 2, "  brak rozwiązania", va="center",
                    ha="left", fontsize=6.5, color="black")
        elif s["verdict"] == "gotówka":
            ax.text(0, yi - h / 2, "  gotówka", va="center",
                    ha="left", fontsize=6.5, color="black")
        if s["K"] and s["K"] > 1e-9 and s["verdict"] == "portfolio":
            ax.text(s["J_robust"] + 2, yi - h / 2,
                    f"$K$={s['K']:.1f}".replace(".", ","),
                    va="center", ha="left", fontsize=6.5, color="black")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_DET, label=r"$J_{\mathrm{det}}$"),
        plt.Rectangle((0, 0), 1, 1, color=C_OK, label="odporny: portfel"),
        plt.Rectangle((0, 0), 1, 1, color=C_CASH, label="odporny: gotówka (portfel pusty)"),
        plt.Rectangle((0, 0), 1, 1, color=C_INF, label="odporny: brak rozwiązania"),
    ]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    return fig


def fig_rl_pnl(market):
    names = [_display(m["name"]) for m in market]
    y = np.arange(len(names))[::-1]
    pnl = [(m["pnl"] if m["pnl"] is not None else 0.0) for m in market]
    colors = []
    for m in market:
        if m["opt"] == "portfolio":
            colors.append(C_OK if m["pnl"] >= 0 else C_BAD)
        elif m["opt"] == "brak rozwiązania":
            colors.append(C_INF)
        else:
            colors.append(C_CASH)

    fig, ax = plt.subplots(figsize=(6.7, 6.2))
    ax.barh(y, pnl, height=0.6, color=colors)
    ax.set_yticks(y, names, fontsize=7.5)
    ax.set_xlabel("PnL po równoważeniu RL (USD)")
    ax.axvline(0, color="black", linewidth=0.7)
    ax.grid(axis="y", visible=False)

    for yi, m in zip(y, market):
        if m["opt"] == "brak rozwiązania":
            ax.text(0, yi, "  brak rozwiązania", va="center", ha="left",
                    fontsize=6.5, color="black")
        elif m["opt"] != "portfolio":
            ax.text(0, yi, "  gotówka (portfel pusty)", va="center", ha="left",
                    fontsize=6.5, color="black")
        else:
            ax.text(m["pnl"] + (1 if m["pnl"] >= 0 else -1), yi,
                    f"{m['pnl']:+.1f}", va="center",
                    ha="left" if m["pnl"] >= 0 else "right",
                    fontsize=6.5,
                    color="black")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_OK, label="dodatni PnL (działa)"),
        plt.Rectangle((0, 0), 1, 1, color=C_BAD, label="ujemny PnL (nie działa)"),
        plt.Rectangle((0, 0), 1, 1, color=C_CASH, label="gotówka (portfel pusty)"),
        plt.Rectangle((0, 0), 1, 1, color=C_INF, label="brak rozwiązania"),
    ]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    return fig


def fig_rl_scatter(market):
    pts = [m for m in market if m["opt"] == "portfolio"]
    x = [m["volatility"] for m in pts]
    yy = [m["pnl"] for m in pts]
    colors = [C_OK if m["pnl"] >= 0 else C_BAD for m in pts]
    names = [market_scenarios.SCENARIOS.index(
        next(s for s in market_scenarios.SCENARIOS if s["name"] == m["name"])) + 1
        for m in pts]

    fig, ax = plt.subplots(figsize=(6.7, 4.0))
    ax.scatter(x, yy, c=colors, s=42, edgecolors="white", linewidths=0.6, zorder=3)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Zmienność rynku $\\sigma$ (odch. std. dziennych stóp, 21 dni)")
    ax.set_ylabel("PnL po równoważeniu RL (USD)")
    for xi, yi, n in zip(x, yy, names):
        ax.annotate(str(n), (xi, yi), textcoords="offset points",
                    xytext=(5, 4), fontsize=7)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=C_OK, label="dodatni PnL"),
        plt.Line2D([], [], marker="o", linestyle="", color=C_BAD, label="ujemny PnL"),
    ]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    return fig


def fig_rl_equity():
    models = market_scenarios.load_models()
    curves = [
        ("Silny trend wzrostowy", market_scenarios.SCENARIOS[1], 1, C_BULL, None),
        ("Okres spadków", market_scenarios.SCENARIOS[2], 2, C_BEAR, None),
        ("Trwały okres spadków — model trzyma gotówkę", market_scenarios.SCENARIOS[13], 13, C_FLAT, "--"),
    ]
    fig, ax = plt.subplots(figsize=(6.7, 3.8))
    for label, sc, seed, color, ls in curves:
        eq, why = equity_path(sc, seed, models)
        if eq is None and why == "gotówka":
            eq = np.ones(51)   # płaska linia: kapitał niezmieniony (0 PnL)
        elif eq is None:
            print(f"  equity {label}: {why}")
            continue
        eq = eq / eq[0]        # indeks względem wartości początkowej
        ax.plot(np.arange(len(eq)), eq, color=color, linewidth=1.4,
                linestyle=ls or "-", label=label)
    ax.axhline(1.0, color="black", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Dzień (poza próbą, równoważenie dzienne)")
    ax.set_ylabel("Wartość portfela (indeks, 1 = wartość początkowa)")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def save(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  {path}")
    plt.close(fig)


def main():
    print("Zbieranie wyników stress-testów optymalizacji...")
    stress = collect_stress()
    print("Zbieranie wyników scenariuszy rynkowych RL...")
    market = collect_market()

    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(FIG_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump({"stress": stress, "market": market}, fh, ensure_ascii=False, indent=2)

    print("\nStress testy optymalizacji (J_det / J_robust / K):")
    for s in stress:
        jd = "—" if s["J_det"] is None else f"{s['J_det']:.2f}"
        jr = "—" if s["J_robust"] is None else f"{s['J_robust']:.2f}"
        k = "—" if s["K"] is None else f"{s['K']:.2f}"
        print(f"  {s['name'][:42]:42s} det={jd:>8s} rob={jr:>8s} K={k:>7s} [{s['verdict']}]")

    print("\nScenariusze rynkowe RL (PnL / vol):")
    for m in market:
        pnl = "—" if m["pnl"] is None else f"{m['pnl']:+.2f}"
        vol = "—" if m["volatility"] is None else f"{m['volatility']:.4f}"
        print(f"  {m['name'][:42]:42s} PnL={pnl:>9s} vol={vol} [{m['opt']}]")

    print("\nRysowanie wykresów...")
    save(fig_optimization(stress), "fig1_opt_det_vs_robust")
    save(fig_rl_pnl(market), "fig2_rl_pnl")
    save(fig_rl_scatter(market), "fig3_rl_risk_return")
    save(fig_rl_equity(), "fig4_rl_equity")
    print("Gotowe.")


if __name__ == "__main__":
    main()
