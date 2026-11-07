import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from crypto_explorer_pro.optimization import (
    LOT_SIZE,
    MAX_ENUM_N,
    build_params,
    solve_deterministic,
    solve_deterministic_vns,
    solve_robust,
    solve_robust_vns,
    solve,
    benchmark_base,
    run_stress_scenarios,
    STRESS_SCENARIOS,
    _bit_sums,
)

def _verify_deterministic(p, det):
    if not det["feasible"]:
        return
    q, w, r, a = (np.asarray(p[k], dtype=float) for k in ("q", "w", "r", "a"))
    x = np.asarray(det["x"], dtype=float)
    assert len(x) == len(q)
    assert np.all((x == 0) | (x == 1)), "x musi być wektorem binarnym"
    assert np.dot(w, x) <= p["C"] + 1e-6, "ograniczenie kosztu (3.3) naruszone"
    assert np.dot(r, x) <= p["R_max"] + 1e-6, "ograniczenie ryzyka (3.4) naruszone"
    assert np.all(x <= a + 1e-6), "ograniczenie dostępności (3.5) naruszone"
    assert abs(det["objective"] - np.dot(q, x)) < 1e-6


def _verify_robust(p, rob):
    if not rob["feasible"]:
        return
    q, w, r, a = (np.asarray(p[k], dtype=float) for k in ("q", "w", "r", "a"))
    cls = np.asarray(p["class_of"], dtype=int)
    cf = np.asarray(p["cost_factors"], dtype=float)
    pf = np.asarray(p["profit_factors"], dtype=float)
    x = np.asarray(rob["x"], dtype=float)

    assert np.all((x == 0) | (x == 1))
    assert np.dot(w, x) <= p["C"] + 1e-6
    assert np.dot(r, x) <= p["R_max"] + 1e-6
    assert np.all(x <= a + 1e-6)

    inner = []
    for sc in rob["per_scenario"]:
        m = sc["scenario"]
        y = np.asarray(sc["y"], dtype=float)
        wm = w * cf[m][cls]
        qm = q * pf[m][cls]
        assert np.all((y == 0) | (y == 1))
        assert np.dot(wm, y) <= p["C"] + 1e-6, "koszt scenariuszowy (3.12) naruszony"
        assert np.dot(r, y) <= p["R_max"] + 1e-6, "ryzyko (3.13) naruszone"
        assert np.all(y <= a + 1e-6), "dostępność (3.14) naruszona"
        assert int(np.abs(x - y).sum()) <= p["k"], "globalny obrót (3.15) naruszony"
        for c in set(cls.tolist()):
            in_cls = cls == c
            assert int(np.abs(x[in_cls] - y[in_cls]).sum()) <= p["l"], \
                "obrót w klasie (3.16) naruszony"
        inner.append(sc["inner_objective"])
        assert abs(sc["inner_objective"] - np.dot(qm, y)) < 1e-6

    assert abs(rob["K"] - min(inner)) < 1e-6, "K musi być min po scenariuszach"
    assert rob["worst_scenario"] == int(np.argmin(inner))
    assert abs(rob["objective"] - (rob["base_profit"] + rob["K"])) < 1e-6


def test_bit_sums():
    assert _bit_sums([1.0, 2.0, 4.0]).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_guard_large_n():
    with pytest.raises(ValueError):
        solve_deterministic([1.0] * 13, [1.0] * 13, [1.0] * 13, [1.0] * 13, 10, 10)


def test_deterministic_optimality_small():
    q = [3.0, 1.0, 2.0]
    w = [1.0, 1.0, 1.0]
    r = [1.0, 1.0, 1.0]
    a = [1.0, 1.0, 1.0]
    det = solve_deterministic(q, w, r, a, C=2.0, R_max=2.0)

    best, best_x = -np.inf, None
    for mask in range(1 << 3):
        x = np.array([(mask >> i) & 1 for i in range(3)], dtype=float)
        if np.dot(x, w) <= 2.0 and np.dot(x, r) <= 2.0:
            obj = np.dot(x, q)
            if obj > best:
                best, best_x = obj, x
    assert det["feasible"]
    assert abs(det["objective"] - best) < 1e-9
    assert np.array_equal(np.asarray(det["x"]), best_x)


def test_deterministic_matches_bruteforce_benchmark():
    b = benchmark_base()
    det = solve_deterministic(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"],
                              labels=b["labels"])
    best = -np.inf
    for mask in range(1 << 8):
        x = np.array([(mask >> i) & 1 for i in range(8)], dtype=float)
        if np.dot(x, b["w"]) <= b["C"] + 1e-6 and np.dot(x, b["r"]) <= b["R_max"] + 1e-6:
            best = max(best, np.dot(x, b["q"]))
    assert abs(det["objective"] - best) < 1e-6


def test_deterministic_infeasible_negative_budget():
    b = benchmark_base()
    det = solve_deterministic(b["q"], b["w"], b["r"], b["a"], C=-1.0, R_max=b["R_max"])
    assert not det["feasible"]
    assert det["reason"]


def test_deterministic_infeasible_negative_risk():
    b = benchmark_base()
    det = solve_deterministic(b["q"], b["w"], b["r"], b["a"], C=b["C"], R_max=-0.1)
    assert not det["feasible"]
    assert det["reason"]


def test_deterministic_empty_when_all_profits_negative():
    b = benchmark_base()
    q = [-1.0] * 8
    det = solve_deterministic(q, b["w"], b["r"], b["a"], b["C"], b["R_max"])
    assert det["feasible"]
    assert det["selected"] == []
    assert det["objective"] == 0.0


def test_robust_benchmark_respects_constraints():
    b = benchmark_base()
    rob = solve_robust(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                       class_of=b["class_of"], cost_factors=b["cost_factors"],
                       profit_factors=b["profit_factors"], labels=b["labels"])
    assert rob["feasible"]
    _verify_robust(b, rob)


def test_robust_k_zero_tight_budget_forces_empty():
    b = benchmark_base()
    b = dict(b, C=100.0, k=0)
    det = solve_deterministic(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"],
                              labels=b["labels"])
    rob = solve_robust(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                       class_of=b["class_of"], cost_factors=b["cost_factors"],
                       profit_factors=b["profit_factors"], labels=b["labels"])
    assert det["selected"], "deterministycznie powinna być możliwa jedna pozycja"
    assert rob["feasible"]
    assert rob["selected"] == [], "odpornie (k=0, ciasny budżet) portfel musi być pusty"


def test_robust_l_zero_respects_class_budget():
    b = benchmark_base()
    b = dict(b, l=0)
    rob = solve_robust(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                       class_of=b["class_of"], cost_factors=b["cost_factors"],
                       profit_factors=b["profit_factors"], labels=b["labels"])
    assert rob["feasible"]
    _verify_robust(b, rob)


def test_robust_infeasible_negative_risk():
    b = benchmark_base()
    rob = solve_robust(b["q"], b["w"], b["r"], b["a"], b["C"], -0.1, b["k"], b["l"],
                       class_of=b["class_of"], cost_factors=b["cost_factors"],
                       profit_factors=b["profit_factors"], labels=b["labels"])
    assert not rob["feasible"]
    assert rob["reason"]


def test_build_params_uses_forecast_window_not_full_history():
    n = 100
    px = (100.0 + np.arange(n)).astype(float)  # stale rośnie: pełny zwrot ~99%
    frames = {"btc": pd.DataFrame({"price": px, "volatility_21": np.full(n, 0.03)})}
    p = build_params(frames, ["btc"], forecast_window=30, labels={"btc": "BTC"})
    expected = LOT_SIZE * (px[-1] / px[-31] - 1.0)   # 30-dniowy momentum
    assert abs(p["q"][0] - expected) < 1e-6
    assert p["window"] == [30]
    # Pełny zwrot (px[-1]/px[0]-1 ~ 0.99) jest wyraźnie inny od 30-dniowego (~0.18),
    # więc test łapie błąd "max(0, t-21)".
    assert abs(p["q"][0] - LOT_SIZE * (px[-1] / px[0] - 1.0)) > 10.0


def test_build_params_short_history_uses_available_window():
    n = 23  # short dead series (e.g. long-delisted coin), below the 90-day horizon
    px = np.linspace(100.0, 120.0, n)
    frames = {"btc": pd.DataFrame({"price": px, "volatility_21": np.full(n, 0.03)})}
    p = build_params(frames, ["btc"], labels={"btc": "BTC"})
    assert p["window"] == [n - 1]
    assert abs(p["q"][0] - LOT_SIZE * (px[-1] / px[0] - 1.0)) < 1e-6
    assert p["q"][0] != 0.0


def test_build_params_returns_window_per_asset():
    n = 120
    frames = {
        "a": pd.DataFrame({"price": np.linspace(100, 110, n),
                           "volatility_21": np.full(n, 0.03)}),
        "b": pd.DataFrame({"price": np.linspace(100, 105, 40),
                           "volatility_21": np.full(40, 0.03)}),
    }
    p = build_params(frames, ["a", "b"], labels={"a": "A", "b": "B"})
    assert p["window"] == [90, 39]


def test_deterministic_min_assets_prevents_empty():
    b = benchmark_base()
    q = [-1.0] * 8  # wszystkie prognozy ujemne, ale min_assets wymusza wybór
    det = solve_deterministic(q, b["w"], b["r"], b["a"], b["C"], b["R_max"], min_assets=3)
    assert det["feasible"]
    assert len(det["selected"]) == 3


def test_deterministic_min_assets_infeasible_budget():
    b = benchmark_base()
    det = solve_deterministic(b["q"], b["w"], b["r"], b["a"], C=200.0,
                              R_max=b["R_max"], min_assets=3)
    assert not det["feasible"]  # 3 × 100 = 300 > 200
    assert det["reason"]


def test_robust_min_assets_respected():
    b = dict(benchmark_base(), min_assets=3)
    rob = solve_robust(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                       class_of=b["class_of"], cost_factors=b["cost_factors"],
                       profit_factors=b["profit_factors"], min_assets=3, labels=b["labels"])
    assert rob["feasible"]
    assert sum(rob["x"]) >= 3


def test_stress_scenario_count():
    assert len(STRESS_SCENARIOS) == 20


def test_stress_scenarios_all_run_with_explanation():
    results = run_stress_scenarios()
    assert len(results) == 20
    for r in results:
        assert r["name"]
        assert r["explanation"]
        assert "deterministic" in r and "robust" in r


@pytest.mark.parametrize("idx", range(20))
def test_stress_scenario_verify(idx):
    results = run_stress_scenarios()
    r = results[idx]
    _verify_deterministic(_scenario_params(idx), r["deterministic"])
    _verify_robust(_scenario_params(idx), r["robust"])


def _scenario_params(idx):
    from crypto_explorer_pro.optimization import STRESS_SCENARIOS
    base = benchmark_base()
    return STRESS_SCENARIOS[idx]["mutate"](base)


def test_stress_scenarios_include_non_working_cases():
    results = run_stress_scenarios()
    non_working = [
        r for r in results
        if (not r["deterministic"]["feasible"]
            or not r["deterministic"]["selected"]
            or not r["robust"]["feasible"]
            or not r["robust"]["selected"])
    ]
    assert non_working, "brak przypadków 'nie działa'"
    for r in non_working:
        assert "→" in r["explanation"]


# VNS

def test_vns_matches_exhaustive_benchmark():
    b = benchmark_base()
    args = (b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"])
    kw = dict(class_of=b["class_of"])
    ex = solve_robust(*args, **kw)
    vn = solve_robust_vns(*args, **kw)
    assert vn["feasible"] == ex["feasible"]
    assert abs(vn["objective"] - ex["objective"]) < 1e-6
    assert vn["x"] == ex["x"]
    assert vn["method"] == "vns"
    assert vn["stats"]["evaluations"] > 0
    assert vn["stats"]["seconds"] >= 0


def test_vns_deterministic_matches_exhaustive():
    b = benchmark_base()
    args = (b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"])
    ex = solve_deterministic(*args)
    vn = solve_deterministic_vns(*args)
    assert abs(vn["objective"] - ex["objective"]) < 1e-6
    assert vn["x"] == ex["x"]


def test_vns_respects_constraints():
    b = benchmark_base()
    rob = solve_robust_vns(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"],
                           b["k"], b["l"], class_of=b["class_of"],
                           cost_factors=b["cost_factors"],
                           profit_factors=b["profit_factors"], labels=b["labels"])
    assert rob["feasible"]
    _verify_robust(b, rob)


def test_vns_handles_more_assets_than_exhaustive():
    n = MAX_ENUM_N + 2
    q = [3.0, 5.0, 2.0, 10.0, -4.0, 7.0, 6.0, 8.0, 4.0, 2.0, 9.0, 1.0, 3.0, 2.0]
    w = [LOT_SIZE] * n
    r = [i / (n - 1) for i in range(n)]
    a = [1.0] * n
    cls = [0] * n
    res = solve(q, w, r, a, 900.0, 6.0, 3, 1, class_of=cls, method="auto")
    assert res["method"] == "vns"
    assert res["robust"]["feasible"]
    assert res["robust"]["selected"]


def test_auto_method_uses_exhaustive_within_limit():
    b = benchmark_base()
    res = solve(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                class_of=b["class_of"], method="auto")
    assert res["method"] == "exhaustive"


def test_vns_empty_portfolio_when_all_profits_negative():
    b = benchmark_base()
    det = solve_deterministic_vns([-1.0] * 8, b["w"], b["r"], b["a"],
                                  b["C"], b["R_max"])
    assert det["feasible"]
    assert det["selected"] == []
    assert det["objective"] == 0.0


def test_vns_infeasible_negative_budget():
    b = benchmark_base()
    det = solve_deterministic_vns(b["q"], b["w"], b["r"], b["a"], C=-1.0,
                                  R_max=b["R_max"])
    rob = solve_robust_vns(b["q"], b["w"], b["r"], b["a"], C=-1.0,
                           R_max=b["R_max"], k=b["k"], l=b["l"],
                           class_of=b["class_of"])
    assert not det["feasible"] and det["reason"]
    assert not rob["feasible"] and rob["reason"]


def test_vns_min_assets_respected():
    b = benchmark_base()
    rob = solve_robust_vns([-1.0] * 8, b["w"], b["r"], b["a"], b["C"], b["R_max"],
                           b["k"], b["l"], class_of=b["class_of"], min_assets=3)
    assert rob["feasible"]
    assert sum(rob["x"]) >= 3


@pytest.mark.parametrize("idx", range(20))
def test_vns_matches_exhaustive_on_stress(idx):
    p = _scenario_params(idx)
    args = (p["q"], p["w"], p["r"], p["a"], p["C"], p["R_max"], p["k"], p["l"])
    kw = dict(class_of=p["class_of"], cost_factors=p["cost_factors"],
              profit_factors=p["profit_factors"], min_assets=p.get("min_assets", 0))
    ex = solve_robust(*args, **kw)
    vn = solve_robust_vns(*args, **kw)
    assert ex["feasible"] == vn["feasible"]
    if ex["feasible"]:
        assert abs(ex["objective"] - vn["objective"]) < 1e-6
        assert vn["x"] == ex["x"]
