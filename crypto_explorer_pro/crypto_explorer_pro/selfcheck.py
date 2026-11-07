import os

import numpy as np
import pandas as pd

from .config import COINS
from .optimization import (
    CLASS_OF, LOT_SIZE, benchmark_base, build_params, run_stress_scenarios, solve,
    verify_result,
)
from .portfolio import COIN_IDS, LABELS, Holding, Portfolio, rebalance_plan
from .rl.data import build_asset_features, load_cached_dataset
from .rl.policies import blended_weights, build_rebalance_timeline

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
CACHE_DAYS = 365


def _synthetic_frames(n_days: int = 240, seed: int = 7) -> dict[str, pd.DataFrame]:
    # Offline frames with the same feature columns as the real pipeline.
    rng = np.random.default_rng(seed)
    frames = {}
    for i, cid in enumerate(COIN_IDS):
        rets = rng.normal(0.0005 * (i - 6), 0.02, n_days)
        raw = pd.DataFrame({
            "timestamp": pd.date_range("2025-01-01", periods=n_days, freq="D"),
            "price": 100.0 * np.cumprod(1.0 + rets),
            "volume": rng.uniform(1e6, 5e6, n_days),
        })
        frames[cid] = build_asset_features(raw)
    return frames


def _check_config() -> list[str]:
    problems = []
    if len(COIN_IDS) != 12:
        problems.append(f"{len(COIN_IDS)} monet zamiast 12")
    missing = [c for c in COIN_IDS if c not in CLASS_OF]
    if missing:
        problems.append(f"brak klasy 3x3 dla: {', '.join(missing)}")
    if set(COINS.values()) != set(COIN_IDS):
        problems.append("lista monet w config.py różni się od portfolio.py")
    missing_labels = [c for c in COIN_IDS if c not in LABELS]
    if missing_labels:
        problems.append(f"brak etykiety dla: {', '.join(missing_labels)}")
    return problems


def _check_params(frames) -> list[str]:
    p = build_params(frames, COIN_IDS, labels=LABELS)
    problems = []
    n = len(COIN_IDS)
    for key in ("q", "w", "r", "a", "class_of", "labels"):
        if len(p[key]) != n:
            problems.append(f"{key}: {len(p[key])} wartości zamiast {n}")
    if any(abs(w - LOT_SIZE) > 1e-9 for w in p["w"]):
        problems.append("koszt pozycji w_n różny od LOT_SIZE")
    if any(r < -1e-9 or r > 1 + 1e-9 for r in p["r"]):
        problems.append("ryzyko r_n poza [0, 1]")
    if all(abs(q) < 1e-12 for q in p["q"]):
        problems.append("prognozy q są zerowe — historia krótsza niż horyzont momentum")
    if len(p.get("window", [])) != n:
        problems.append("brak horyzontu momentum dla części aktywów")
    return problems


def _check_deterministic(base, det) -> list[str]:
    problems = []
    if not det["feasible"]:
        return [f"brak rozwiązania: {det['reason']}"]
    q = np.asarray(base["q"], dtype=float)
    w = np.asarray(base["w"], dtype=float)
    r = np.asarray(base["r"], dtype=float)
    x = np.asarray(det["x"], dtype=float)
    if not np.all((x == 0) | (x == 1)):
        problems.append("x nie jest wektorem binarnym")
    if float(x @ w) > base["C"] + 1e-6:
        problems.append("naruszone ograniczenie budżetu (3.3)")
    if float(x @ r) > base["R_max"] + 1e-6:
        problems.append("naruszone ograniczenie ryzyka (3.4)")
    if abs(det["objective"] - float(x @ q)) > 1e-6:
        problems.append("zysk niezgodny z Σ q·x")
    if not det["selected"]:
        problems.append("pusty portfel przy dodatnich prognozach benchmarku")
    return problems


def _check_robust(base, res) -> list[str]:
    report = verify_result(base, res, base["C"], base["R_max"], base["k"], base["l"],
                           base["min_assets"])
    if report["ok"]:
        return []
    return [f"{c['label']}: {c['detail']}" for c in report["checks"] if not c["ok"]]


def _check_stress() -> list[str]:
    results = run_stress_scenarios()
    problems = []
    if len(results) != 20:
        problems.append(f"{len(results)} scenariuszy zamiast 20")
    if not all(r["explanation"] for r in results):
        problems.append("scenariusz bez opisu wyniku")
    if not results[0]["deterministic"]["feasible"]:
        problems.append("scenariusz bazowy nie ma rozwiązania")
    return problems


def _sample_portfolio() -> Portfolio:
    return Portfolio([Holding(cid, LABELS[cid], 1.0, 100.0) for cid in COIN_IDS])


def _check_portfolio() -> list[str]:
    prices = {cid: 100.0 for cid in COIN_IDS}
    problems = []

    default = Portfolio()
    if any(h.quantity != 0 for h in default.holdings):
        problems.append("domyślny portfel nie jest pusty — powinien startować od zera")
    empty_snap = default.snapshot(prices)
    if empty_snap["total_value"] != 0 or empty_snap["pnl"] != 0:
        problems.append("pusty portfel ma niezerową wartość")

    snap = _sample_portfolio().snapshot(prices)
    if len(snap["rows"]) != len(COIN_IDS):
        problems.append(f"{len(snap['rows'])} pozycji zamiast {len(COIN_IDS)}")
    total = sum(r["value"] for r in snap["rows"])
    if abs(total - snap["total_value"]) > 1e-6:
        problems.append("wartość portfela niezgodna z sumą pozycji")
    if abs(sum(r["weight"] for r in snap["rows"]) - 1.0) > 1e-6:
        problems.append("wagi pozycji nie sumują się do 1")
    if abs(snap["pnl"] - (snap["total_value"] - snap["total_invested"])) > 1e-6:
        problems.append("P&L niezgodny z wartością i kosztem zakupu")
    return problems


def _check_rebalance() -> list[str]:
    pf = _sample_portfolio()
    prices = {cid: 100.0 for cid in COIN_IDS}
    plan = rebalance_plan(pf, prices, vol=0.02)
    tw = plan["target_weights"]
    problems = []
    if len(tw) != len(COIN_IDS) + 1:
        problems.append("wagi docelowe bez pozycji gotówkowej")
    if abs(float(np.sum(tw)) - 1.0) > 1e-6:
        problems.append("wagi docelowe nie sumują się do 1")
    if any(t["fee"] < 0 or t["tax"] < 0 for t in plan["trades"]):
        problems.append("ujemne koszty transakcyjne")
    total = plan["snapshot"]["total_value"]
    for i, t in enumerate(plan["trades"]):
        current = plan["snapshot"]["rows"][i]["value"]
        if abs(t["delta"] - (tw[i] * total - current)) > 1e-6:
            problems.append(f"{t['label']}: delta niezgodna z wagą docelową")
            break
    return problems


def _check_agents(frames) -> list[str]:
    n = len(COIN_IDS)
    problems = []
    weights = blended_weights(0.02, n)["final_weights"]
    if len(weights) != n + 1:
        problems.append(f"{len(weights)} wag zamiast {n + 1}")
    if abs(float(np.sum(weights)) - 1.0) > 1e-6:
        problems.append("wagi agentów nie sumują się do 1")
    if np.any(weights < -1e-9):
        problems.append("ujemne wagi agentów")

    timeline = build_rebalance_timeline(frames, _sample_portfolio(), COIN_IDS)
    if len(timeline) != len(frames[COIN_IDS[0]]):
        problems.append("timeline krótszy niż dane wejściowe")
    for day in timeline:
        if abs(float(np.sum(day["weights"])) - 1.0) > 1e-6:
            problems.append("wagi w timeline nie sumują się do 1")
            break
    return problems


def _coins_word(n: int) -> str:
    if n == 1:
        return "1 moneta"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} monety"
    return f"{n} monet"


def _check_cache() -> tuple[list[str], str]:
    paths = {cid: os.path.join(CACHE_DIR, f"{cid}_{CACHE_DAYS}.csv") for cid in COIN_IDS}
    missing = [cid for cid, path in paths.items() if not os.path.exists(path)]
    if missing:
        return [], f"pominięto — brak {len(missing)} plików w {os.path.basename(CACHE_DIR)}/"
    try:
        frames = load_cached_dataset(CACHE_DIR, COIN_IDS, CACHE_DAYS)
        # Raw row counts — load_cached_dataset already trims every series to the shortest.
        raw = {
            cid: pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])
            for cid, path in paths.items()
        }
    except Exception as e:
        return [f"nie można wczytać cache: {e}"], ""

    problems = [
        f"{cid}: brak price/volatility_21" for cid, df in frames.items()
        if not {"price", "volatility_21"} <= set(df.columns)
    ]
    counts = {cid: len(df) for cid, df in raw.items()}
    last = {cid: df["timestamp"].iloc[-1] for cid, df in raw.items()}
    longest = max(counts.values())
    short = [f"{cid} ({counts[cid]} dni, ostatni {last[cid]:%Y-%m-%d})"
             for cid in counts if counts[cid] < 0.5 * longest]
    if short:
        problems.append("serie znacznie krótsze niż reszta: " + ", ".join(short)
                        + " — timeline RL obcina się do najkrótszej")
    elif longest < 60:
        problems.append(f"wszystkie serie są krótkie (najdłuższa ma {longest} dni)")

    newest = max(last.values())
    ends: dict = {}
    for cid in counts:
        if counts[cid] >= 0.5 * longest:
            ends.setdefault(last[cid].date(), []).append(cid)
    if ends and (newest.date() - min(ends)).days > 7:
        spread = ", ".join(f"{d}: {_coins_word(len(cids))}" for d, cids in sorted(ends.items()))
        problems.append(f"cache pobrany w różnych terminach ({spread}) — dni w seriach się "
                        "nie pokrywają, usuń data_cache/ i pobierz dane ponownie")
    return problems, f"{min(counts.values())}-{longest} dni w {os.path.basename(CACHE_DIR)}/"


def run_checks(include_cache: bool = True) -> list[dict]:
    frames = _synthetic_frames()
    base = benchmark_base()
    res = solve(base["q"], base["w"], base["r"], base["a"],
                base["C"], base["R_max"], base["k"], base["l"],
                class_of=base["class_of"], cost_factors=base["cost_factors"],
                profit_factors=base["profit_factors"], min_assets=base["min_assets"],
                labels=base["labels"])

    raw = [
        ("Konfiguracja (12 monet, klasy 3x3)", _check_config(), ""),
        ("Parametry z danych (momentum 90d)", _check_params(frames), ""),
        ("Model deterministyczny (3.1)-(3.6)", _check_deterministic(base, res["deterministic"]), ""),
        ("Model odporny (3.9)-(3.17)", _check_robust(base, res), ""),
        ("Stress testy (20 scenariuszy)", _check_stress(), ""),
        ("Portfel i wycena", _check_portfolio(), ""),
        ("Plan rebalancingu", _check_rebalance(), ""),
        ("Agenci RL (fallback softmax)", _check_agents(frames), ""),
    ]
    if include_cache:
        cache_problems, cache_detail = _check_cache()
        raw.append(("Dane z cache", cache_problems, cache_detail))

    out = []
    for name, problems, detail in raw:
        if detail.startswith("pominięto"):
            out.append({"name": name, "status": "skip", "detail": detail})
        elif problems:
            out.append({"name": name, "status": "fail", "detail": "; ".join(problems)})
        else:
            out.append({"name": name, "status": "ok", "detail": detail})
    return out


def format_report(results: list[dict]) -> str:
    marks = {"ok": "✓", "fail": "✗", "skip": "–"}
    lines = ["SELF-CHECK — Crypto Explorer Pro", ""]
    for i, r in enumerate(results, start=1):
        line = f"  {i}. {marks[r['status']]} {r['name']}"
        if r["detail"] and r["status"] == "ok":
            line += f"  ({r['detail']})"
        lines.append(line)
        if r["status"] == "fail" and r["detail"]:
            lines.append(f"       {r['detail']}")
    ok = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] == "fail")
    skipped = sum(1 for r in results if r["status"] == "skip")
    lines.append("")
    verdict = "OK" if not failed else "BŁĘDY"
    summary = f"WYNIK: {verdict} — {ok}/{len(results)} sprawdzeń przeszło"
    if skipped:
        summary += f", {skipped} pominięto"
    lines.append(summary)
    return "\n".join(lines)


def main() -> int:
    results = run_checks()
    print(format_report(results))
    return 1 if any(r["status"] == "fail" for r in results) else 0
