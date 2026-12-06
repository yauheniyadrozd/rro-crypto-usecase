"""Czas wykonania metody dokładnej (2^N) i VNS dla N ∈ {12, 20, 30, 50}.

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 vns_timing.py

Wyniki: figures/vns_timing_results.csv oraz figures/vns_timing.{png,pdf}.
Metoda dokładna jest mierzalna tylko dla N <= 12 (ograniczenie MAX_ENUM_N).
"""

import csv
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle

figstyle.apply()

from crypto_explorer_pro.optimization import (
    LOT_SIZE,
    _normalize_risk,
    COST_FACTORS,
    PROFIT_FACTORS,
    solve_robust,
    solve_robust_vns,
    solve_deterministic_vns,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

NS = [12, 20, 30, 50]
REPEATS = 3

C_EXACT = figstyle.PASTEL["gray"]
C_DET = figstyle.PASTEL["blue"]
C_ROB = figstyle.PASTEL["rose"]


def make_instance(n, seed):
    rng = np.random.default_rng(seed)
    ret = rng.uniform(-0.04, 0.12, n)
    vol = rng.uniform(0.01, 0.06, n)
    cls = [int(x) for x in rng.integers(0, 3, n)]
    return {
        "q": (LOT_SIZE * ret).tolist(),
        "w": [LOT_SIZE] * n,
        "r": _normalize_risk(vol).tolist(),
        "a": [1.0] * n,
        "class_of": cls,
        "labels": [f"a{i + 1}" for i in range(n)],
        "C": 500.0,
        "R_max": 2.0,
        "k": 2,
        "l": 1,
    }


def _median_time(fn, *args, **kwargs):
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    rows = []
    for n in NS:
        p = make_instance(n, seed=1234)
        t_det = _median_time(
            solve_deterministic_vns, p["q"], p["w"], p["r"], p["a"],
            p["C"], p["R_max"], min_assets=0, labels=p["labels"],
        )
        t_rob = _median_time(
            solve_robust_vns, p["q"], p["w"], p["r"], p["a"],
            p["C"], p["R_max"], p["k"], p["l"], class_of=p["class_of"],
            cost_factors=COST_FACTORS, profit_factors=PROFIT_FACTORS,
            min_assets=0, labels=p["labels"],
        )
        t_exact = None
        if n <= 12:
            t_exact = _median_time(
                solve_robust, p["q"], p["w"], p["r"], p["a"],
                p["C"], p["R_max"], p["k"], p["l"], class_of=p["class_of"],
                cost_factors=COST_FACTORS, profit_factors=PROFIT_FACTORS,
                min_assets=0, labels=p["labels"],
            )
        rows.append({"N": n, "exact_s": t_exact, "vns_det_s": t_det, "vns_rob_s": t_rob})
        ex = f"{t_exact:.4f}" if t_exact is not None else "—"
        print(f"N={n:>2d}  dokładna(2^N)={ex:>10s}s  VNS det={t_det:.4f}s  VNS rob={t_rob:.4f}s")

    csv_path = os.path.join(FIG_DIR, "vns_timing_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["N", "exact_s", "vns_det_s", "vns_rob_s"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\nCSV: {csv_path}")

    fig = _plot(rows)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"vns_timing.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wykres: {path}")
    plt.close(fig)


def _plot(rows):
    n = [r["N"] for r in rows]
    det = [r["vns_det_s"] for r in rows]
    rob = [r["vns_rob_s"] for r in rows]

    t12 = next(r["exact_s"] for r in rows if r["N"] == 12)
    extrapolate = [t12 * 2 ** (nn - 12) for nn in n]

    fig, ax = plt.subplots(figsize=(6.7, 3.8))
    ax.plot(n, det, marker="o", markersize=4, linewidth=1.4,
            color=C_DET, label="VNS (deterministyczny)")
    ax.plot(n, rob, marker="o", markersize=4, linewidth=1.4,
            color=C_ROB, label="VNS (odporny)")
    ax.plot(n, extrapolate, linestyle="--", linewidth=1.2,
            color=C_EXACT, label=r"dokładna $2^N$ (ekstrapolacja)")
    ax.scatter([12], [t12], color=C_EXACT, zorder=5)
    ax.annotate(f"{t12:.2f}".replace(".", ",") + " s", (12, t12),
                textcoords="offset points", xytext=(4, -12), fontsize=7,
                color="black")

    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xlabel(r"Liczba aktywów $N$")
    ax.set_ylabel("Czas wykonania [s] (skala log.)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
