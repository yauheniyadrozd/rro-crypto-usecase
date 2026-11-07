import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crypto_explorer_pro.optimization import benchmark_base, solve, verify_result
from crypto_explorer_pro.selfcheck import format_report, run_checks


def _solve_benchmark():
    base = benchmark_base()
    res = solve(base["q"], base["w"], base["r"], base["a"],
                base["C"], base["R_max"], base["k"], base["l"],
                class_of=base["class_of"], cost_factors=base["cost_factors"],
                profit_factors=base["profit_factors"], min_assets=base["min_assets"],
                labels=base["labels"])
    return base, res


def test_selfcheck_passes_without_cache():
    results = run_checks(include_cache=False)
    failed = [r for r in results if r["status"] == "fail"]
    assert not failed, format_report(results)


def test_verify_result_accepts_solver_output():
    base, res = _solve_benchmark()
    report = verify_result(base, res, base["C"], base["R_max"], base["k"], base["l"],
                           base["min_assets"])
    assert report["ok"], report
    assert report["source"] == "odporny"
    assert all(c["ok"] for c in report["checks"])


def test_verify_result_detects_broken_objective():
    base, res = _solve_benchmark()
    broken = copy.deepcopy(res)
    broken["robust"]["objective"] += 100
    report = verify_result(base, broken, base["C"], base["R_max"], base["k"], base["l"],
                           base["min_assets"])
    bad = [c["label"] for c in report["checks"] if not c["ok"]]
    assert "Zysk = bazowy + K" in bad
    assert not report["ok"]


def test_verify_result_detects_budget_violation():
    base, res = _solve_benchmark()
    report = verify_result(base, res, -1.0, base["R_max"], base["k"], base["l"],
                           base["min_assets"])
    bad = [c["label"] for c in report["checks"] if not c["ok"]]
    assert "Budżet" in bad
