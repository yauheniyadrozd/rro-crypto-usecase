import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_explorer_pro.optimization import benchmark_base, run_stress_scenarios, solve
from crypto_explorer_pro.report import build_report, export_report


def _benchmark_result():
    b = benchmark_base()
    res = solve(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
                class_of=b["class_of"], method="auto")
    return b, res


def _market_sample():
    return [
        {"name": "Hossa", "desc": "rynek rośnie", "opt": "portfolio",
         "portfolio": ["BTC", "ETH"], "pnl": 12.5, "volatility": 0.02,
         "works": True, "reason": "dodatni PnL"},
        {"name": "Bessa", "desc": "rynek spada", "opt": "portfolio",
         "portfolio": ["BTC"], "pnl": -8.0, "volatility": 0.03,
         "works": False, "reason": "ujemny PnL (rebalancing traci)"},
        {"name": "Krach", "desc": "nagły spadek", "opt": "pusty portfel",
         "portfolio": [], "pnl": None, "volatility": None, "works": False,
         "reason": "wszystkie prognozowane zyski są niedodatnie"},
        {"name": "Ujemny budżet", "desc": "niedopuszczalny budżet",
         "opt": "brak rozwiązania", "portfolio": [], "pnl": None,
         "volatility": None, "works": False, "reason": "budżet C = -1 jest ujemny"},
    ]


def test_report_sections():
    b, res = _benchmark_result()
    text = build_report(params=b, C=b["C"], R_max=b["R_max"], k=b["k"], l=b["l"],
                        result=res, stress=run_stress_scenarios())
    for header in ("# Raport scenariuszowy", "## 1. Parametry",
                   "## 3. Stress testy", "## 5. Kiedy rozwiązanie działa",
                   "## 6. Ograniczenia"):
        assert header in text
    assert "Werdykt" in text
    assert "Scenariusz bazowy" in text


def test_report_skips_missing_sections():
    b, res = _benchmark_result()
    text = build_report(params=b, C=b["C"], R_max=b["R_max"], k=b["k"], l=b["l"],
                        result=res, stress=run_stress_scenarios())
    assert "## 2. Porównanie metod" not in text
    assert "## 4. Scenariusze rynkowe" not in text


def test_report_comparison_reports_agreement():
    b, res = _benchmark_result()
    ex = solve(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
               class_of=b["class_of"], method="exhaustive")
    vn = solve(b["q"], b["w"], b["r"], b["a"], b["C"], b["R_max"], b["k"], b["l"],
               class_of=b["class_of"], method="vns")
    text = build_report(params=b, C=b["C"], R_max=b["R_max"], k=b["k"], l=b["l"],
                        result=res, comparison={"exhaustive": ex["robust"],
                                                "vns": vn["robust"]})
    assert "## 2. Porównanie metod" in text
    assert "Zgodność portfeli" in text
    assert "Przyspieszenie VNS" in text


def test_report_market_section_and_counts():
    b, res = _benchmark_result()
    text = build_report(params=b, C=b["C"], R_max=b["R_max"], k=b["k"], l=b["l"],
                        result=res, market=_market_sample(), rl_source="modele PPO")
    assert "## 4. Scenariusze rynkowe" in text
    assert "modele PPO" in text
    assert "działa w **1/4**" in text
    assert "**Nie działa** — portfel wyznaczony, ale RL traci (1/4)" in text
    assert "**Gotówka** — model nie kupuje (1/4)" in text
    assert "**Brak rozwiązania** (1/4)" in text


def test_report_limits_follows_constants():
    b, res = _benchmark_result()
    text = build_report(params=b, C=b["C"], R_max=b["R_max"], k=b["k"], l=b["l"],
                        result=res)
    assert "N ≤ 12" in text
    assert "VNS" in text


def test_export_report_writes_markdown(tmp_path):
    b, res = _benchmark_result()
    target = tmp_path / "raport.md"
    path = export_report(str(target), params=b, C=b["C"], R_max=b["R_max"],
                         k=b["k"], l=b["l"], result=res,
                         stress=run_stress_scenarios())
    assert os.path.exists(path)
    with open(path, encoding="utf-8") as fh:
        content = fh.read()
    assert content.startswith("# Raport scenariuszowy")
    assert content.endswith("\n")
