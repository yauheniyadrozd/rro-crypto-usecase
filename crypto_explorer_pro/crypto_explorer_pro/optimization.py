import copy
import itertools
import time

import numpy as np

LOT_SIZE = 100.0
FORECAST_WINDOW = 90   # momentum forecast horizon in days (q_n)
MAX_ENUM_N = 12

# Asset classes (G = 3); keys are CoinGecko ids.
CLASS_LABELS = ["Layer-1 / smart contract", "Exchange token", "DeFi / oracle"]
CLASS_OF = {
    "bitcoin": 0, "ethereum": 0, "solana": 0, "cardano": 0, "avalanche-2": 0,
    "polygon-ecosystem-token": 0, "dogecoin": 0,
    "binancecoin": 1,
    "chainlink": 2, "uniswap": 2, "aave": 2, "maker": 2,
}

# Scenarios S = {0 nominal, 1 pessimistic, 2 optimistic}.
SCENARIO_LABELS = ["nominalny", "pesymistyczny", "optymistyczny"]

# 3x3 matrices: rows = scenario, columns = asset class.
COST_FACTORS = np.array([
    [1.00, 1.00, 1.00],   # nominal
    [1.04, 1.06, 1.10],   # pessimistic (costs rise, DeFi most)
    [0.97, 0.96, 0.94],   # optimistic
])
PROFIT_FACTORS = np.array([
    [1.00, 1.00, 1.00],   # nominal
    [0.90, 0.88, 0.80],   # pessimistic (profits fall)
    [1.06, 1.05, 1.12],   # optimistic
])


# Helpers

def _check_n(n: int) -> None:
    if n > MAX_ENUM_N:
        raise ValueError(
            f"Model binarny jest rozwiązywany wyczerpująco (2^N podzbiorów); "
            f"N={n} > {MAX_ENUM_N}. Dla większych N użyj metody VNS "
            f"(method='vns') albo solwera MILP."
        )


def _to_arrays(q, w, r, a):
    return (
        np.asarray(q, dtype=float),
        np.asarray(w, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(a, dtype=float),
    )


def _bit_sums(values) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    size = 1 << n
    sums = np.zeros(size, dtype=float)
    for mask in range(1, size):
        lsb = mask & -mask
        sums[mask] = sums[mask ^ lsb] + vals[lsb.bit_length() - 1]
    return sums


def _bit_counts(n: int) -> np.ndarray:
    return np.array([mask.bit_count() for mask in range(1 << n)], dtype=int)


def _mask_to_bits(mask: int, n: int) -> list[int]:
    return [1 if (mask >> i) & 1 else 0 for i in range(n)]


def _selected(x: list[int], labels: list[str]) -> list[str]:
    return [labels[i] for i, b in enumerate(x) if b]


def _stamp(res: dict, method: str, t0: float, evaluations: int = 0,
           sweeps: int = 0, shakes: int = 0, restarts: int = 0) -> dict:
    res["method"] = method
    res["stats"] = {
        "seconds": float(time.perf_counter() - t0),
        "evaluations": int(evaluations),
        "sweeps": int(sweeps),
        "shakes": int(shakes),
        "restarts": int(restarts),
    }
    return res


def _normalize_risk(r_raw) -> np.ndarray:
    r = np.asarray(r_raw, dtype=float)
    lo, hi = float(r.min()), float(r.max())
    if hi - lo < 1e-12:
        return np.full_like(r, 0.5 if hi > 1e-12 else 0.0)
    return (r - lo) / (hi - lo)


def _deterministic_infeasible_reason(w, r, a, C, R_max, min_assets=0) -> str:
    avail = np.asarray(a, dtype=float)
    if avail.sum() <= 0:
        return "Brak rozwiązania: żaden aktyw nie jest dostępny na rynku (a_n = 0)."
    if C < 0:
        return f"Brak rozwiązania: budżet C = {C:g} jest ujemny (pusty portfel ma koszt 0 > C)."
    if R_max < 0:
        return f"Brak rozwiązania: limit ryzyka R_max = {R_max:g} jest ujemny (pusty portfel ma ryzyko 0 > R_max)."
    w_av = np.asarray(w, dtype=float)[avail > 0]
    if w_av.min() > C:
        return (f"Budżet C = {C:g} jest mniejszy niż koszt najtańszej pozycji "
                f"({w_av.min():g}) — nie można kupić żadnego aktywa.")
    if min_assets > 0 and min_assets > int(avail.sum()):
        return (f"Minimalna liczba pozycji ({min_assets}) przekracza liczbę "
                f"dostępnych aktywów ({int(avail.sum())}).")
    if min_assets > 0 and min_assets * w_av.min() > C:
        return (f"Budżet C = {C:g} nie wystarcza na minimalną liczbę pozycji "
                f"({min_assets} × {w_av.min():g}).")
    r_av = np.asarray(r, dtype=float)[avail > 0]
    if r_av.min() > R_max:
        return (f"Limit ryzyka R_max = {R_max:g} jest niższy niż najniższe ryzyko "
                f"pojedynczego aktywa ({r_av.min():.3f}) — nie można wybrać żadnego aktywa.")
    return "Brak rozwiązania: ograniczenia są zbyt restrykcyjne."


# Deterministic problem (3.1)-(3.6)

def solve_deterministic(q, w, r, a, C, R_max, min_assets=0, labels=None) -> dict:
    t0 = time.perf_counter()
    q, w, r, a = _to_arrays(q, w, r, a)
    n = len(q)
    _check_n(n)
    if labels is None:
        labels = [f"a{i + 1}" for i in range(n)]

    cost = _bit_sums(w)
    risk = _bit_sums(r)
    profit = _bit_sums(q)
    counts = _bit_counts(n)

    avail_mask = 0
    for i, ai in enumerate(a):
        if ai:
            avail_mask |= (1 << i)
    unavail_mask = ((1 << n) - 1) ^ avail_mask
    masks = np.arange(1 << n)
    avail_ok = (masks & unavail_mask) == 0

    feasible = (cost <= C + 1e-9) & (risk <= R_max + 1e-9) & avail_ok & (counts >= min_assets)

    if not feasible.any():
        return _stamp({
            "feasible": False,
            "x": None,
            "objective": None,
            "selected": [],
            "total_cost": None,
            "total_risk": None,
            "reason": _deterministic_infeasible_reason(w, r, a, C, R_max, min_assets),
        }, "exhaustive", t0, 1 << n)

    obj = np.where(feasible, profit, -np.inf)
    best = int(np.argmax(obj))
    x = _mask_to_bits(best, n)
    return _stamp({
        "feasible": True,
        "x": x,
        "objective": float(profit[best]),
        "selected": _selected(x, labels),
        "total_cost": float(cost[best]),
        "total_risk": float(risk[best]),
        "reason": "",
    }, "exhaustive", t0, 1 << n)


# Robust problem with corrections (3.9)-(3.17)

def solve_robust(q, w, r, a, C, R_max, k, l, class_of=None,
                 cost_factors=None, profit_factors=None, min_assets=0, labels=None) -> dict:
    # Exhaustive 2^N scan. min_assets applies to the base portfolio x; y may be smaller.
    t0 = time.perf_counter()
    q, w, r, a = _to_arrays(q, w, r, a)
    n = len(q)
    _check_n(n)
    if labels is None:
        labels = [f"a{i + 1}" for i in range(n)]
    if class_of is None:
        class_of = [0] * n
    cls = np.asarray(class_of, dtype=int)
    if cost_factors is None:
        cost_factors = COST_FACTORS
    if profit_factors is None:
        profit_factors = PROFIT_FACTORS
    cost_factors = np.asarray(cost_factors, dtype=float)
    profit_factors = np.asarray(profit_factors, dtype=float)
    n_scen = cost_factors.shape[0]
    risk = _bit_sums(r)
    nom_cost = _bit_sums(w)
    nom_profit = _bit_sums(q)
    counts = _bit_counts(n)

    scen_cost = [_bit_sums(w * cost_factors[m][cls]) for m in range(n_scen)]
    scen_profit = [_bit_sums(q * profit_factors[m][cls]) for m in range(n_scen)]

    avail_mask = 0
    for i, ai in enumerate(a):
        if ai:
            avail_mask |= (1 << i)
    unavail_mask = ((1 << n) - 1) ^ avail_mask
    masks = np.arange(1 << n)
    avail_ok = (masks & unavail_mask) == 0

    base_feasible = (nom_cost <= C + 1e-9) & (risk <= R_max + 1e-9) & avail_ok & (counts >= min_assets)

    class_masks: dict[int, int] = {}
    for i, c in enumerate(cls):
        class_masks.setdefault(int(c), 0)
        class_masks[int(c)] |= (1 << i)
    class_mask_list = list(class_masks.values())

    feas_y = [
        (scen_cost[m] <= C + 1e-9) & (risk <= R_max + 1e-9) & avail_ok
        for m in range(n_scen)
    ]

    best_obj = -np.inf
    best_x = None
    best_scen_results: dict[int, tuple[float, int]] = {}

    for x in range(1 << n):
        if not base_feasible[x]:
            continue

        scen_results: dict[int, tuple[float, int]] = {}
        robust_ok = True
        for m in range(n_scen):
            inner_best = -np.inf
            inner_y = None
            for y in range(1 << n):
                if not feas_y[m][y]:
                    continue
                diff = x ^ y
                if diff.bit_count() > k:
                    continue
                if any((diff & cm).bit_count() > l for cm in class_mask_list):
                    continue
                p = scen_profit[m][y]
                if p > inner_best:
                    inner_best = p
                    inner_y = y
            if inner_best == -np.inf:
                robust_ok = False
                break
            scen_results[m] = (inner_best, inner_y)

        if not robust_ok:
            continue

        K = min(v[0] for v in scen_results.values())
        obj = nom_profit[x] + K
        if obj > best_obj:
            best_obj = obj
            best_x = x
            best_scen_results = dict(scen_results)

    if best_x is None:
        if not base_feasible.any():
            reason = _deterministic_infeasible_reason(w, r, a, C, R_max, min_assets)
        else:
            reason = (
                "Brak rozwiązania odpornego: żaden portfel bazowy nie ma "
                "dopuszczalnej korekty we wszystkich scenariuszach (koszty "
                "scenariuszowe przekraczają budżet przy ograniczeniach korekt k/l)."
            )
        return _stamp({
            "feasible": False,
            "x": None, "y": None, "worst_scenario": None,
            "objective": None, "base_profit": None, "K": None,
            "selected": [], "per_scenario": [], "reason": reason,
        }, "exhaustive", t0, 1 << n)

    return _stamp(_robust_pack(best_x, best_scen_results, q, labels),
                  "exhaustive", t0, 1 << n)


def _robust_pack(x_mask: int, scen_map: dict[int, tuple[float, int]],
                 q, labels) -> dict:
    # scen_map: scenario -> (correction value, y mask); shared by both solvers.
    n = len(q)
    x_bits = _mask_to_bits(x_mask, n)
    worst = min(scen_map, key=lambda m: scen_map[m][0])
    K = float(scen_map[worst][0])
    y_bits = _mask_to_bits(scen_map[worst][1], n)

    per_scenario = []
    for m in sorted(scen_map):
        inner_obj, inner_y = scen_map[m]
        y_m = _mask_to_bits(inner_y, n)
        per_scenario.append({
            "scenario": m,
            "label": SCENARIO_LABELS[m] if m < len(SCENARIO_LABELS) else str(m),
            "inner_objective": float(inner_obj),
            "y": y_m,
            "selected": _selected(y_m, labels),
        })

    x_arr = np.asarray(x_bits, dtype=float)
    base_profit = float(np.asarray(q, dtype=float) @ x_arr)
    return {
        "feasible": True,
        "x": x_bits,
        "y": y_bits,
        "worst_scenario": worst,
        "objective": float(base_profit + K),
        "base_profit": base_profit,
        "K": K,
        "selected": _selected(x_bits, labels),
        "per_scenario": per_scenario,
        "reason": "",
    }


# VNS (variable neighborhood search)

MAX_VNS_FLIPS = 200_000   # max size of the admissible-correction matrix
VNS_RESTARTS = 3
VNS_PATIENCE = 20
VNS_MAX_SHAKES = 40
VNS_MAX_SWEEPS = 4000


def _mask_matrix(masks, n: int) -> np.ndarray:
    return np.array([[(int(m) >> i) & 1 for i in range(n)] for m in masks],
                    dtype=np.int8)


def _flip_masks(n: int, k: int, l: int, cls, avail) -> list[int]:
    # All y △ x differences: |F| <= k and <= l per class, available assets only.
    available = [i for i in range(n) if np.asarray(avail, dtype=float)[i] > 0]
    cls_arr = np.asarray(cls, dtype=int)
    limit = max(0, min(int(k), len(available)))
    masks = [0]
    for size in range(1, limit + 1):
        for combo in itertools.combinations(available, size):
            counts: dict[int, int] = {}
            for i in combo:
                c = int(cls_arr[i])
                counts[c] = counts.get(c, 0) + 1
            if any(v > int(l) for v in counts.values()):
                continue
            mask = 0
            for i in combo:
                mask |= 1 << i
            masks.append(mask)
    if len(masks) > MAX_VNS_FLIPS:
        raise ValueError(
            f"Zbyt duże sąsiedztwo korekt: {len(masks)} podzbiorów (limit "
            f"{MAX_VNS_FLIPS}). Zmniejsz k lub l."
        )
    return masks


def _moves(n: int, a) -> list[list[int]]:
    # Base-portfolio moves: single flips and pairs (swap, add+remove).
    idx = [i for i in range(n) if np.asarray(a, dtype=float)[i] > 0]
    singles = [1 << i for i in idx]
    pairs = [(1 << idx[i]) | (1 << idx[j])
             for i in range(len(idx)) for j in range(i + 1, len(idx))]
    return [moves for moves in (singles, pairs) if moves]


def _greedy_starts(q, w, r, a, C, R_max, min_assets, restarts, seed) -> list[int]:
    n = len(q)
    avail = np.asarray(a, dtype=float) > 0
    rng = np.random.default_rng(seed + 1)
    orders = [
        np.argsort(-np.asarray(q, dtype=float), kind="stable"),   # highest profit
        np.argsort(np.asarray(w, dtype=float), kind="stable"),    # cheapest
        np.argsort(np.asarray(r, dtype=float), kind="stable"),    # safest
    ]
    for _ in range(max(0, int(restarts))):
        orders.append(rng.permutation(n))

    starts: list[int] = []
    if C >= 0 and R_max >= 0 and min_assets <= 0:
        starts.append(0)   # an empty portfolio is always feasible
    for order in orders:
        mask = 0
        cost = risk = 0.0
        count = 0
        for i in order:
            i = int(i)
            if not avail[i]:
                continue
            if cost + w[i] > C + 1e-9 or risk + r[i] > R_max + 1e-9:
                continue
            if q[i] <= 0 and count >= min_assets:
                continue
            mask |= 1 << i
            cost += w[i]
            risk += r[i]
            count += 1
        if count >= min_assets:
            starts.append(mask)
    return sorted(set(starts))


def _vns(score, starts, moves, seed=0, patience=VNS_PATIENCE,
         max_shakes=VNS_MAX_SHAKES) -> tuple[int | None, float, dict]:
    # Descent over N1..Nkmax, then a random shake around the incumbent.
    stats = {"evaluations": 0, "sweeps": 0, "shakes": 0, "restarts": 0}
    rng = np.random.default_rng(seed)

    def evaluate(masks):
        if not masks:
            return np.array([], dtype=float)
        vals = np.asarray(score(masks), dtype=float)
        stats["evaluations"] += len(masks)
        return vals

    kmax = len(moves)
    if not starts:
        return None, -np.inf, stats

    vals = evaluate(list(starts))
    j = int(np.argmax(vals))
    if not np.isfinite(vals[j]):
        return None, -np.inf, stats
    best_mask, best_val = starts[j], float(vals[j])
    stats["restarts"] = len(starts)
    if kmax == 0:
        return best_mask, best_val, stats

    cur_mask, cur_val = best_mask, best_val
    k = 0
    stall = 0
    while stats["shakes"] < max_shakes and stats["sweeps"] < VNS_MAX_SWEEPS:
        candidates = [cur_mask ^ mv for mv in moves[k]]
        vals = evaluate(candidates)
        stats["sweeps"] += 1
        j = int(np.argmax(vals))
        if np.isfinite(vals[j]) and vals[j] > cur_val + 1e-9:
            cur_mask, cur_val = candidates[j], float(vals[j])
            if cur_val > best_val + 1e-9:
                best_mask, best_val = cur_mask, cur_val
                stall = 0
            k = 0
            continue

        k += 1
        if k < kmax:
            continue

        stall += 1
        if stall >= patience:
            break
        deep = moves[kmax - 1]
        shake = deep[int(rng.integers(len(deep)))]
        candidate = best_mask ^ shake
        vals = evaluate([candidate])
        if np.isfinite(vals[0]):
            cur_mask, cur_val = candidate, float(vals[0])
        else:
            cur_mask, cur_val = best_mask, best_val
        k = 0
        stats["shakes"] += 1

    return best_mask, best_val, stats


def solve_deterministic_vns(q, w, r, a, C, R_max, min_assets=0, labels=None,
                            seed=0, restarts=VNS_RESTARTS,
                            patience=VNS_PATIENCE,
                            max_shakes=VNS_MAX_SHAKES) -> dict:
    t0 = time.perf_counter()
    q, w, r, a = _to_arrays(q, w, r, a)
    n = len(q)
    if labels is None:
        labels = [f"a{i + 1}" for i in range(n)]

    def score(masks):
        X = _mask_matrix(masks, n)
        ok = ((X @ w <= C + 1e-9) & (X @ r <= R_max + 1e-9)
              & (X.sum(axis=1) >= min_assets))
        out = np.full(len(masks), -np.inf)
        if ok.any():
            out[ok] = X[ok] @ q
        return out

    starts = _greedy_starts(q, w, r, a, C, R_max, min_assets, restarts, seed)
    best, _val, stats = _vns(score, starts, _moves(n, a), seed=seed,
                             patience=patience, max_shakes=max_shakes)

    if best is None:
        return _stamp({
            "feasible": False,
            "x": None,
            "objective": None,
            "selected": [],
            "total_cost": None,
            "total_risk": None,
            "reason": _deterministic_infeasible_reason(w, r, a, C, R_max, min_assets),
        }, "vns", t0, stats["evaluations"], stats["sweeps"], stats["shakes"],
            stats["restarts"])

    x = _mask_to_bits(best, n)
    x_arr = np.asarray(x, dtype=float)
    return _stamp({
        "feasible": True,
        "x": x,
        "objective": float(x_arr @ q),
        "selected": _selected(x, labels),
        "total_cost": float(x_arr @ w),
        "total_risk": float(x_arr @ r),
        "reason": "",
    }, "vns", t0, stats["evaluations"], stats["sweeps"], stats["shakes"],
        stats["restarts"])


def solve_robust_vns(q, w, r, a, C, R_max, k, l, class_of=None,
                     cost_factors=None, profit_factors=None, min_assets=0,
                     labels=None, seed=0, restarts=VNS_RESTARTS,
                     patience=VNS_PATIENCE,
                     max_shakes=VNS_MAX_SHAKES) -> dict:
    # VNS only searches the base portfolio x; every y is solved exactly.
    t0 = time.perf_counter()
    q, w, r, a = _to_arrays(q, w, r, a)
    n = len(q)
    if labels is None:
        labels = [f"a{i + 1}" for i in range(n)]
    if class_of is None:
        class_of = [0] * n
    cls = np.asarray(class_of, dtype=int)
    if cost_factors is None:
        cost_factors = COST_FACTORS
    if profit_factors is None:
        profit_factors = PROFIT_FACTORS
    cost_factors = np.asarray(cost_factors, dtype=float)
    profit_factors = np.asarray(profit_factors, dtype=float)
    n_scen = cost_factors.shape[0]

    flips = _flip_masks(n, k, l, cls, a)
    flip_mat = _mask_matrix(flips, n)
    profit_m = [q * profit_factors[m][cls] for m in range(n_scen)]
    cost_m = [w * cost_factors[m][cls] for m in range(n_scen)]

    def inner_values(X) -> np.ndarray:
        # X: (B, n) -> K(x); exact maximum over admissible corrections y.
        Y = X[:, None, :] ^ flip_mat[None, :, :]
        inner = []
        for qm, wm in zip(profit_m, cost_m):
            ok = (Y @ wm <= C + 1e-9) & (Y @ r <= R_max + 1e-9)
            inner.append(np.where(ok, Y @ qm, -np.inf).max(axis=1))
        return np.min(np.vstack(inner), axis=0)

    def score(masks):
        X = _mask_matrix(masks, n)
        ok = ((X @ w <= C + 1e-9) & (X @ r <= R_max + 1e-9)
              & (X.sum(axis=1) >= min_assets))
        out = np.full(len(masks), -np.inf)
        if ok.any():
            Xi = X[ok]
            K = inner_values(Xi)
            vals = Xi @ q + K
            vals[~np.isfinite(K)] = -np.inf
            out[ok] = vals
        return out

    starts = _greedy_starts(q, w, r, a, C, R_max, min_assets, restarts, seed)
    best, _val, stats = _vns(score, starts, _moves(n, a), seed=seed,
                             patience=patience, max_shakes=max_shakes)

    if best is None:
        if not starts or starts == [0]:
            # Nothing beyond the empty portfolio is feasible -> budget, risk or
            # min_assets is the actual cause.
            reason = _deterministic_infeasible_reason(w, r, a, C, R_max, min_assets)
        else:
            reason = (
                "Brak rozwiązania odpornego: żaden zbadany portfel bazowy nie ma "
                "dopuszczalnej korekty we wszystkich scenariuszach (koszty "
                "scenariuszowe przekraczają budżet przy ograniczeniach korekt k/l)."
            )
        return _stamp({
            "feasible": False,
            "x": None, "y": None, "worst_scenario": None,
            "objective": None, "base_profit": None, "K": None,
            "selected": [], "per_scenario": [], "reason": reason,
        }, "vns", t0, stats["evaluations"], stats["sweeps"], stats["shakes"],
            stats["restarts"])

    X = _mask_matrix([best], n)
    Y = X ^ flip_mat
    scen_map: dict[int, tuple[float, int]] = {}
    for m, (qm, wm) in enumerate(zip(profit_m, cost_m)):
        ok = (Y @ wm <= C + 1e-9) & (Y @ r <= R_max + 1e-9)
        prof = np.where(ok, Y @ qm, -np.inf)
        j = int(np.argmax(prof))
        scen_map[m] = (float(prof[j]), best ^ flips[j])

    return _stamp(_robust_pack(best, scen_map, q, labels),
                  "vns", t0, stats["evaluations"], stats["sweeps"],
                  stats["shakes"], stats["restarts"])


def solve(q, w, r, a, C, R_max, k, l, class_of=None,
          cost_factors=None, profit_factors=None, min_assets=0, labels=None,
          method="auto", seed=0) -> dict:
    # method: "auto" (exact up to MAX_ENUM_N assets, VNS above), "exhaustive" or "vns".
    chosen = (method or "auto").lower()
    if chosen == "auto":
        chosen = "exhaustive" if len(q) <= MAX_ENUM_N else "vns"

    if chosen == "vns":
        det = solve_deterministic_vns(q, w, r, a, C, R_max,
                                      min_assets=min_assets, labels=labels, seed=seed)
        rob = solve_robust_vns(q, w, r, a, C, R_max, k, l, class_of=class_of,
                               cost_factors=cost_factors,
                               profit_factors=profit_factors,
                               min_assets=min_assets, labels=labels, seed=seed)
    else:
        det = solve_deterministic(q, w, r, a, C, R_max,
                                  min_assets=min_assets, labels=labels)
        rob = solve_robust(q, w, r, a, C, R_max, k, l, class_of=class_of,
                           cost_factors=cost_factors,
                           profit_factors=profit_factors,
                           min_assets=min_assets, labels=labels)
    return {"deterministic": det, "robust": rob, "method": chosen}


def verify_result(params, result, C, R_max, k, l, min_assets=0) -> dict:
    # Checks the robust portfolio when feasible, otherwise the deterministic one
    # (the same result the Portfolio tab receives).
    rob = result["robust"]
    det = result["deterministic"]
    source = "odporny" if rob["feasible"] else "deterministyczny"
    res = rob if source == "odporny" else det
    checks: list[dict] = []

    def add(label, ok, detail):
        checks.append({"label": label, "ok": bool(ok), "detail": detail})

    if not res["feasible"]:
        add("Dopuszczalność", False, res["reason"] or "brak rozwiązania")
        return {"source": source, "checks": checks, "ok": False}

    q = np.asarray(params["q"], dtype=float)
    w = np.asarray(params["w"], dtype=float)
    r = np.asarray(params["r"], dtype=float)
    x = np.asarray(res["x"], dtype=float)

    cost = float(x @ w)
    risk = float(x @ r)
    n_pos = int(x.sum())
    empty = " (portfel pusty)" if n_pos == 0 else ""

    add("Budżet", cost <= C + 1e-9, f"koszt {cost:.2f} ≤ C {C:g}{empty}")
    add("Ryzyko", risk <= R_max + 1e-9, f"ryzyko {risk:.3f} ≤ R_max {R_max:g}")
    if min_assets > 0:
        add("Min. liczba pozycji", n_pos >= min_assets, f"{n_pos} ≥ {min_assets}")
    else:
        add("Min. liczba pozycji", True, "bez ograniczenia")

    if source != "odporny":
        ok = all(c["ok"] for c in checks)
        return {"source": source, "checks": checks, "ok": ok}

    base_profit = float(x @ q)
    add("Zysk bazowy", abs(base_profit - res["base_profit"]) < 1e-6,
        f"{res['base_profit']:.2f} = Σ q·x")
    add("Zysk = bazowy + K", abs(res["objective"] - (res["base_profit"] + res["K"])) < 1e-6,
        f"{res['objective']:.2f} = {res['base_profit']:.2f} + {res['K']:.2f}")

    class_of = np.asarray(params["class_of"], dtype=int)
    classes = sorted(set(int(c) for c in class_of))
    over_k: list[str] = []
    over_l: list[str] = []
    for sc in res["per_scenario"]:
        diff = np.abs(np.asarray(res["x"], dtype=int) - np.asarray(sc["y"], dtype=int))
        if int(diff.sum()) > k:
            over_k.append(f"{sc['label']}: {int(diff.sum())} > {k}")
        for c in classes:
            n_cls = int(diff[class_of == c].sum())
            if n_cls > l:
                over_l.append(f"{sc['label']}/klasa {c + 1}: {n_cls} > {l}")
    add("Korekta globalna k", not over_k, "|x△y| ≤ k w każdym scenariuszu"
        if not over_k else "; ".join(over_k))
    add("Korekta w klasie l", not over_l, f"≤ {l} na klasę w każdym scenariuszu"
        if not over_l else "; ".join(over_l))

    worst = res["per_scenario"][res["worst_scenario"]]
    add("Najgorszy scenariusz", abs(res["K"] - worst["inner_objective"]) < 1e-6,
        f"K = {res['K']:.2f} = min po scenariuszach ({worst['label']})")
    add("Korekta w każdym scenariuszu", len(res["per_scenario"]) == len(SCENARIO_LABELS),
        f"{len(res['per_scenario'])}/{len(SCENARIO_LABELS)} scenariuszy ma korektę y")

    ok = all(c["ok"] for c in checks)
    return {"source": source, "checks": checks, "ok": ok}


# Params from market data

def build_params(frames, coin_ids, lot_size: float = LOT_SIZE, t: int = -1,
                 forecast_window: int = FORECAST_WINDOW,
                 labels: dict | None = None, class_of_map: dict | None = None) -> dict:
    # q_n = lot * (price_t / price_{t-window} - 1), w_n = lot,
    # r_n = normalized 21-day volatility, a_n = 1 (all assets available).
    out_q, out_w, out_r, out_a, out_cls, out_labels, out_window = [], [], [], [], [], [], []
    for cid in coin_ids:
        df = frames[cid]
        px = df["price"].to_numpy()
        t_abs = t if t >= 0 else len(px) + t
        # Short history: use the longest lookback available instead of q = 0.
        window = max(0, min(int(forecast_window), t_abs))
        lookback = t_abs - window
        ret = float(px[t_abs] / px[lookback] - 1.0) if window > 0 else 0.0
        vol = float(df["volatility_21"].iloc[t_abs]) if "volatility_21" in df.columns else 0.0
        out_q.append(lot_size * ret)
        out_w.append(lot_size)
        out_r.append(vol)
        out_a.append(1.0)
        out_cls.append((class_of_map or CLASS_OF).get(cid, 0))
        out_labels.append(labels.get(cid, cid) if labels else cid)
        out_window.append(window)
    return {
        "labels": out_labels,
        "class_of": out_cls,
        "q": out_q,
        "w": out_w,
        "r": _normalize_risk(out_r).tolist(),
        "a": out_a,
        "window": out_window,
    }


# Synthetic benchmark + 20 stress scenarios

def benchmark_base() -> dict:
    ret = np.array([0.03, 0.05, 0.02, 0.10, -0.04, 0.07, 0.06, 0.08])
    vol = np.array([0.020, 0.030, 0.025, 0.050, 0.060, 0.050, 0.040, 0.055])
    return {
        "labels": ["BTC", "ETH", "BNB", "SOL", "ADA", "AVAX", "LINK", "UNI"],
        "class_of": [0, 0, 1, 0, 0, 0, 2, 2],
        "q": (LOT_SIZE * ret).tolist(),
        "w": [LOT_SIZE] * 8,
        "r": _normalize_risk(vol).tolist(),
        "a": [1.0] * 8,
        "C": 500.0,
        "R_max": 2.0,
        "k": 2,
        "l": 1,
        "min_assets": 0,
        "cost_factors": COST_FACTORS,
        "profit_factors": PROFIT_FACTORS,
    }


def _scenario(name, description, mutate):
    return {"name": name, "description": description, "mutate": mutate}


def _mutate(mutator):
    def _run(base):
        p = copy.deepcopy(base)
        mutator(p)
        return p
    return _run


def _set_q(p, idx, value):
    q = list(p["q"])
    if isinstance(idx, int):
        q[idx] = value
    else:
        for i in idx:
            q[i] = value
    p["q"] = q


def _set_q_multi(p, idxs, value):
    _set_q(p, idxs, value)


def _set_vol_scale(p, scale):
    # r is already normalized; scale and normalize again.
    r = np.asarray(p["r"], dtype=float)
    p["r"] = _normalize_risk(r * scale).tolist()


STRESS_SCENARIOS = [
    _scenario("Scenariusz bazowy", "Warunki referencyjne (benchmark).",
              _mutate(lambda p: p)),
    _scenario("Krach BTC (-40%)", "Gwałtowny spadek Bitcoina — prognozowany zysk BTC mocno ujemny.",
              _mutate(lambda p: _set_q(p, 0, LOT_SIZE * -0.40))),
    _scenario("Hossa altcoinów (+20%)", "Altcoiny (SOL, ADA, AVAX, LINK, UNI) rosną o 20%.",
              _mutate(lambda p: _set_q_multi(p, (3, 4, 5, 6, 7), LOT_SIZE * 0.20))),
    _scenario("Skok zmienności (x3)", "Zmienność całego rynku rośnie trzykrotnie.",
              _mutate(lambda p: _set_vol_scale(p, 3.0))),
    _scenario("Spadek zmienności (÷3)", "Rynek się uspokaja — zmienność spada trzykrotnie.",
              _mutate(lambda p: _set_vol_scale(p, 1.0 / 3.0))),
    _scenario("BTC niedostępny (a=0)", "Bitcoin chwilowo niedostępny na rynku.",
              _mutate(lambda p: p.__setitem__("a", [0.0, 1, 1, 1, 1, 1, 1, 1]))),
    _scenario("Zakaz korekt (k=0), ciasny budżet", "Brak możliwości korekty portfela i budżet na jedną pozycję — odporność może wymusić pusty portfel.",
              _mutate(lambda p: p.update({"k": 0, "C": 100.0}))),
    _scenario("Zakaz korekt w klasie (l=0)", "Nie wolno zmieniać liczby pozycji w obrębie żadnej klasy.",
              _mutate(lambda p: p.update({"l": 0}))),
    _scenario("Wzrost kosztów DeFi (+15%)", "Koszty wejścia w aktywa DeFi rosną we wszystkich scenariuszach.",
              _mutate(lambda p: _scale_cost_class(p, 2, 1.15))),
    _scenario("Kryzys płynności (koszty +10%)", "Koszty transakcyjne rosną o 10% w każdej klasie.",
              _mutate(lambda p: _scale_cost_all(p, 1.10))),
    _scenario("BTC i ETH spadają (-25%)", "Największe kapitalizacje tracą 25%.",
              _mutate(lambda p: _set_q_multi(p, (0, 1), LOT_SIZE * -0.25))),
    _scenario("Atak na DeFi (-50%)", "UNI i LINK tracą połowę prognozowanego zysku.",
              _mutate(lambda p: _set_q_multi(p, (6, 7), LOT_SIZE * -0.50))),
    _scenario("BNB +30%", "Wzrost tokena giełdowego.",
              _mutate(lambda p: _set_q(p, 2, LOT_SIZE * 0.30))),
    _scenario("SOL +40%", "Silny wzrost Solany.",
              _mutate(lambda p: _set_q(p, 3, LOT_SIZE * 0.40))),
    _scenario("Bessa: wszystkie stopy ujemne", "Cały rynek spada — model powinien zrezygnować z zakupów.",
              _mutate(lambda p: _set_q_multi(p, range(8), LOT_SIZE * -0.15))),
    _scenario("Budżet na jedną pozycję (C=100)", "Kapitał pozwala na zakup tylko jednej pozycji.",
              _mutate(lambda p: p.update({"C": 100.0}))),
    _scenario("Bardzo niski limit ryzyka (R_max=0.3)", "Dopuszczalne są tylko najbezpieczniejsze aktywa.",
              _mutate(lambda p: p.update({"R_max": 0.3}))),
    _scenario("Ekstremalny pesymizm (koszt +20%, zysk -20%)", "Wszystkie koszty rosną, zyski spadają.",
              _mutate(lambda p: _pessimistic_all(p, 1.20, 0.80))),
    _scenario("Budżet poniżej kosztu pozycji (C=50)", "Budżet mniejszy niż koszt jednej pozycji — portfel pusty.",
              _mutate(lambda p: p.update({"C": 50.0}))),
    _scenario("Ujemny limit ryzyka (R_max=-0.1)", "Niedopuszczalny limit ryzyka — brak rozwiązania.",
              _mutate(lambda p: p.update({"R_max": -0.1}))),
]


def _scale_cost_class(p, cls_idx, scale):
    cf = np.array(p["cost_factors"], dtype=float).copy()
    cf[:, cls_idx] *= scale
    p["cost_factors"] = cf


def _scale_cost_all(p, scale):
    p["cost_factors"] = np.array(p["cost_factors"], dtype=float) * scale


def _pessimistic_all(p, cost_scale, profit_scale):
    p["cost_factors"] = np.array(p["cost_factors"], dtype=float) * cost_scale
    p["profit_factors"] = np.array(p["profit_factors"], dtype=float) * profit_scale


def empty_portfolio_reason(q, w, r, a, C, R_max) -> str:
    # Why the model buys nothing; reused by reports and the GUI.
    q = np.asarray(q, dtype=float)
    w = np.asarray(w, dtype=float)
    r = np.asarray(r, dtype=float)
    avail = np.asarray(a, dtype=float) > 0
    if not avail.any():
        return "żaden aktyw nie jest dostępny na rynku"
    if np.all(q[avail] <= 0):
        return "wszystkie prognozowane zyski są niedodatnie — opłaca się trzymać gotówkę"
    affordable = avail & (w <= C)
    if not affordable.any():
        return (f"budżet {C:g} jest mniejszy niż koszt najtańszej pozycji "
                f"({w[avail].min():g})")
    within_risk = affordable & (r <= R_max)
    if not within_risk.any():
        return (f"limit ryzyka {R_max:g} wyklucza wszystkie dostępne aktywa")
    if np.all(q[within_risk] <= 0):
        return ("w limicie ryzyka żadne aktywo nie ma dodatniej prognozy zysku")
    return "ograniczenia budżetu/ryzyka uniemożliwiają zyskowny wybór"


def _empty_reason(p) -> str:
    return empty_portfolio_reason(p["q"], p["w"], p["r"], p["a"],
                                  p["C"], p["R_max"])


def _explain_outcome(p, res, description) -> str:
    det = res["deterministic"]
    rob = res["robust"]
    parts = [description]
    if not det["feasible"]:
        parts.append(f"→ BRAK ROZWIĄZANIA: {det['reason']}")
    elif not det["selected"]:
        parts.append(f"→ Portfel pusty, bo {_empty_reason(p)}.")
    else:
        parts.append(f"→ Deterministycznie wybrano: {', '.join(det['selected'])}.")

    if not rob["feasible"]:
        parts.append(f"→ Odpornie BRAK ROZWIĄZANIA: {rob['reason']}")
    elif not rob["selected"]:
        parts.append("→ Odpornie portfel pusty: żadna pozycja nie jest odporna "
                     "(korekta nie ratuje scenariusza pesymistycznego przy danych k/l).")
    else:
        worst = rob["per_scenario"][rob["worst_scenario"]]
        parts.append(f"→ Odpornie wybrano: {', '.join(rob['selected'])}"
                     f" (korekta w scenariuszu '{worst['label']}': "
                     f"{', '.join(worst['selected']) or 'brak'}).")
    return " ".join(parts)


def run_stress_scenarios(base: dict | None = None,
                         method: str = "auto") -> list[dict]:
    base = base or benchmark_base()
    results = []
    for sc in STRESS_SCENARIOS:
        p = sc["mutate"](base)
        res = solve(
            p["q"], p["w"], p["r"], p["a"],
            p["C"], p["R_max"], p["k"], p["l"],
            class_of=p["class_of"],
            cost_factors=p["cost_factors"],
            profit_factors=p["profit_factors"],
            min_assets=p.get("min_assets", 0),
            labels=p["labels"],
            method=method,
        )
        results.append({
            "name": sc["name"],
            "description": sc["description"],
            "method": res["method"],
            "deterministic": res["deterministic"],
            "robust": res["robust"],
            "explanation": _explain_outcome(p, res, sc["description"]),
        })
    return results
