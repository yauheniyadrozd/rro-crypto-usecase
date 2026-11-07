import numpy as np
import pandas as pd

from crypto_explorer_pro.optimization import (
    LOT_SIZE, build_params, empty_portfolio_reason, solve,
)
from crypto_explorer_pro.portfolio import Portfolio, Holding, COIN_IDS, LABELS
from crypto_explorer_pro.rl.data import build_asset_features
from crypto_explorer_pro.rl.policies import build_rebalance_timeline

DAYS = 150
SPLIT = 100  
FEE_RATE = 0.001

ALL = tuple(COIN_IDS)  # every coin: market-wide shock

BASE_PRICE = {
    "bitcoin": 60000.0, "ethereum": 3000.0, "binancecoin": 500.0,
    "solana": 150.0, "cardano": 1.0, "avalanche-2": 35.0,
    "polygon-ecosystem-token": 0.5, "chainlink": 15.0, "uniswap": 8.0,
    "aave": 150.0, "maker": 2000.0, "dogecoin": 0.2,
}
SCENARIOS = [
    {"name": "Hossa (umiarkowana)", "desc": "rynek rośnie powoli", "drift": 0.0015, "vol": 0.02},
    {"name": "Silna hossa", "desc": "silny wzrost", "drift": 0.004, "vol": 0.025},
    {"name": "Bessa", "desc": "rynek spada", "drift": -0.002, "vol": 0.02},
    {"name": "Krach", "desc": "nagły spadek całego rynku", "drift": 0.0, "vol": 0.02,
     "shocks": [(60, 66, ALL, -0.15)]},
    {"name": "Odbicie V", "desc": "spadek i szybkie odbicie", "drift": 0.0, "vol": 0.02,
     "shocks": [(60, 66, ALL, -0.15), (67, 95, ALL, 0.05)]},
    {"name": "Szczyt i spadek", "desc": "wzrost i potem spadek", "drift": 0.0, "vol": 0.02,
     "shocks": [(50, 75, ALL, 0.03), (76, 100, ALL, -0.02)]},
    {"name": "Wysoka zmienność", "desc": "duże wahania", "drift": 0.0, "vol": 0.06},
    {"name": "Niska zmienność", "desc": "spokojny rynek", "drift": 0.001, "vol": 0.008},
    {"name": "Ruch boczny", "desc": "brak trendu", "drift": 0.0, "vol": 0.01},
    {"name": "Krach BTC", "desc": "spada tylko Bitcoin", "drift": 0.001, "vol": 0.02,
     "shocks": [(60, 66, ("bitcoin",), -0.20)]},
    {"name": "Krach DeFi", "desc": "spadają LINK i UNI", "drift": 0.001, "vol": 0.02,
     "shocks": [(60, 66, ("chainlink", "uniswap"), -0.25)]},
    {"name": "Rajd altcoinów", "desc": "rosną SOL/ADA/AVAX", "drift": 0.001, "vol": 0.02,
     "shocks": [(40, 100, ("solana", "cardano", "avalanche-2"), 0.006)]},
    {"name": "Rajd BNB", "desc": "rośnie token giełdowy", "drift": 0.001, "vol": 0.02,
     "shocks": [(40, 100, ("binancecoin",), 0.008)]},
    {"name": "Persistent bear", "desc": "wszystko długo spada", "drift": -0.005, "vol": 0.02},
    {"name": "Persistent bull", "desc": "wszystko długo rośnie", "drift": 0.005, "vol": 0.02},
    {"name": "Ciasny budżet (C=90)", "desc": "budżet poniżej kosztu pozycji", "drift": 0.001, "vol": 0.02, "C": 90.0},
    {"name": "Ciasny limit ryzyka (R_max=0.1)", "desc": "tylko najbezpieczniejsze", "drift": 0.001, "vol": 0.02, "R_max": 0.1},
    {"name": "Ujemny budżet (C=-1)", "desc": "niedopuszczalny budżet", "drift": 0.001, "vol": 0.02, "C": -1.0},
    {"name": "Zakaz korekt + ciasny budżet", "desc": "k=0 i budżet na jedną pozycję", "drift": 0.001, "vol": 0.02, "k": 0, "C": 100.0},
    {"name": "Bessa + min_assets=3", "desc": "spadek, ale wymuszone 3 pozycje", "drift": -0.002, "vol": 0.02, "min_assets": 3},
]


def _generate_frames(sc, seed):
    rng = np.random.default_rng(seed)
    frames = {}
    for cid in COIN_IDS:
        rets = rng.normal(sc["drift"], sc["vol"], DAYS)
        for start, end, coins, add in sc.get("shocks", []):
            if coins is None or cid in coins:
                rets[start:end] += add
        price = BASE_PRICE[cid] * np.cumprod(1.0 + rets)
        volume = rng.uniform(1e6, 1e8, DAYS)
        ts = pd.date_range("2024-01-01", periods=DAYS, freq="D")
        frames[cid] = pd.DataFrame({"timestamp": ts, "price": price, "volume": volume})
    return frames


def load_models():
    try:
        from crypto_explorer_pro.rl.agents import load_agents
        models = load_agents("models")
        expected = len(COIN_IDS) * 6 + (len(COIN_IDS) + 1)
        if models["realist"].observation_space.shape[0] != expected:
            return None  # models trained for a different coin count -> fallback
        return models
    except Exception:
        return None


def _simulate(frames, portfolio, timeline):
    qty = {cid: portfolio.quantity(cid) for cid in COIN_IDS}
    cash = 0.0
    last_vol = 0.0
    for t, day in enumerate(timeline):
        px = {cid: float(frames[cid]["price"].iloc[t]) for cid in COIN_IDS}
        total = sum(qty[cid] * px[cid] for cid in COIN_IDS) + cash
        w = day["weights"]
        for i, cid in enumerate(COIN_IDS):
            delta = w[i] * total - qty[cid] * px[cid]
            if abs(delta) > 1e-9:
                qty[cid] += delta / px[cid]
                cash -= delta + abs(delta) * FEE_RATE
        last_vol = day["volatility"]
    final_px = {cid: float(frames[cid]["price"].iloc[-1]) for cid in COIN_IDS}
    final_value = sum(qty[cid] * final_px[cid] for cid in COIN_IDS) + cash
    return final_value - portfolio.total_invested(), last_vol


def _run_scenario(sc, models, seed):
    frames = _generate_frames(sc, seed)
    ff = {cid: build_asset_features(frames[cid]) for cid in COIN_IDS}

    C = sc.get("C", 500.0)
    R = sc.get("R_max", 2.0)
    k = sc.get("k", 2)
    l = sc.get("l", 1)
    min_assets = sc.get("min_assets", 0)

    params = build_params(ff, COIN_IDS, labels=LABELS, t=SPLIT)
    res = solve(params["q"], params["w"], params["r"], params["a"],
                C, R, k, l, class_of=params["class_of"],
                min_assets=min_assets, labels=params["labels"])
    det, rob = res["deterministic"], res["robust"]

    if not det["feasible"] and not rob["feasible"]:
        return _result(sc, "brak rozwiązania", [], None, None, False,
                       det["reason"] or rob["reason"])

    x = rob["x"] if rob["feasible"] else det["x"]
    selected = rob["selected"] if rob["feasible"] else det["selected"]
    if not selected:
        # Cause order: deterministic infeasibility (budget/risk), then negative
        # forecasts, then robustness (the correction cannot save the scenario).
        if not det["feasible"]:
            why = det["reason"]
        elif not det["selected"]:
            why = empty_portfolio_reason(params["q"], params["w"], params["r"],
                                         params["a"], C, R)
        else:
            why = ("odpornie pusty portfel — żadna pozycja nie przechodzi "
                   "scenariusza pesymistycznego przy danych k/l")
        return _result(sc, "pusty portfel", [], None, None, False, why)

    split_px = {cid: float(ff[cid]["price"].iloc[SPLIT]) for cid in COIN_IDS}
    holdings = []
    for i, cid in enumerate(COIN_IDS):
        px = split_px[cid]
        qty = LOT_SIZE / px if (x[i] and px > 0) else 0.0
        holdings.append(Holding(cid, LABELS[cid], qty, px if px > 0 else 0.0))
    portfolio = Portfolio(holdings)

    ff_fwd = {cid: ff[cid].iloc[SPLIT:].reset_index(drop=True) for cid in COIN_IDS}
    timeline = build_rebalance_timeline(ff_fwd, portfolio, COIN_IDS, models=models)
    pnl, vol = _simulate(ff_fwd, portfolio, timeline)

    works = pnl >= 0
    reason = "dodatni PnL" if works else "ujemny PnL (rebalancing traci)"
    return _result(sc, "portfolio", selected, pnl, vol, works, reason)


def _result(sc, opt, selected, pnl, vol, works, reason):
    return {
        "name": sc["name"], "desc": sc["desc"], "opt": opt,
        "portfolio": selected, "pnl": pnl, "volatility": vol,
        "works": works, "reason": reason,
    }


def conclusion(results: list[dict]) -> str:
    works = [r for r in results if r["works"]]
    fails = [r for r in results if not r["works"]]
    empty = [r for r in fails if r["opt"] == "pusty portfel"]
    infeasible = [r for r in fails if r["opt"] == "brak rozwiązania"]
    loss = [r for r in fails if r["opt"] == "portfolio"]

    total = len(results)
    lines = ["=" * 68, "WNIOSEK", "=" * 68]
    lines.append(f"Działa w {len(works)}/{total} scenariuszach, "
                 f"nie działa w {len(fails)}/{total}.")
    lines.append("")
    lines.append("Optymalizacja odporna wybiera portfel, gdy prognozy zysku (momentum 90d)")
    lines.append("są dodatnie i ograniczenia są luźne — głównie w hossie i przy niskiej")
    lines.append("zmienności. Nie działa, gdy:")
    if empty:
        names = ", ".join(r["name"].lower() for r in empty)
        lines.append(f"  - portfel pusty ({len(empty)}): {names}")
    if infeasible:
        names = ", ".join(r["name"].lower() for r in infeasible)
        lines.append(f"  - brak rozwiązania ({len(infeasible)}): {names}")
    if loss:
        names = ", ".join(r["name"].lower() for r in loss)
        lines.append(f"  - portfel wyznaczony, ale PnL ujemny ({len(loss)}): {names}")
    lines.append("")
    lines.append("Wnioski:")
    lines.append("  1. W bessie/krachu model trafnie rezygnuje z zakupów (portfel pusty =")
    lines.append("     trzymaj gotówkę) — to zachowanie odporne, nie błąd.")
    lines.append("  2. min_assets wymusza pozycje nawet w bessie, ale wtedy portfel traci")
    lines.append("     (wybiera „najmniej złe” aktywa).")
    lines.append("  3. Rebalancing RL nie gwarantuje zysku — przy spadkach dokłada koszty")
    lines.append("     transakcyjne i pogłębia stratę; działa najlepiej w stabilnej hossie.")
    return "\n".join(lines)


def run_all(models=None, progress=None) -> list[dict]:
    results = []
    for i, sc in enumerate(SCENARIOS):
        results.append(_run_scenario(sc, models, seed=i))
        if progress is not None:
            progress(i + 1, len(SCENARIOS), sc["name"])
    return results


def main():
    models = load_models()
    src = "modele PPO" if models else "fallback deterministyczny (brak models/)"
    print(f"RL: {src}\n")

    results = []
    for i, sc in enumerate(SCENARIOS):
        r = _run_scenario(sc, models, seed=i)
        results.append(r)
        print(f"{i + 1:2d}. {r['name']} — {r['desc']}")
        line = f"    Optymalizacja: {r['opt']}"
        if r["portfolio"]:
            line += f" -> {', '.join(r['portfolio'])}"
        print(line)
        if r["pnl"] is not None:
            print(f"    RL: PnL {r['pnl']:+.2f} USD, zmienność {r['volatility']:.4f}")
        print(f"    Werdykt: {'działa' if r['works'] else 'nie działa'} ({r['reason']})")
        print()

    print(conclusion(results))


if __name__ == "__main__":
    main()
