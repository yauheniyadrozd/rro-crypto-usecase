import os
from datetime import datetime

from .optimization import (
    LOT_SIZE,
    MAX_ENUM_N,
    FORECAST_WINDOW,
    benchmark_base,
    build_params,
    run_stress_scenarios,
    solve,
    verify_result,
)

REPORT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports"
)
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache"
)

METHOD_LABELS = {
    "exhaustive": "dokładna (wyczerpujący przegląd 2^N)",
    "vns": "VNS (variable neighborhood search)",
    "auto": "auto",
}


# Helpers

def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(" --- " for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(out)


def _num(value, fmt: str = "{:.2f}", missing: str = "—") -> str:
    return missing if value is None else fmt.format(value)


def _items(selected: list[str]) -> str:
    return ", ".join(selected) if selected else "brak (pusty portfel)"


def _reason(text: str | None) -> str:
    text = (text or "").strip()
    return text[:1].upper() + text[1:] if text else "—"


def _momentum(params) -> str:
    if not params:
        return "—"
    windows = params.get("window")
    if not windows:
        return f"{FORECAST_WINDOW} dni"
    lo, hi = min(windows), max(windows)
    text = f"{lo} dni" if lo == hi else f"{lo}–{hi} dni"
    if lo < FORECAST_WINDOW:
        text += f" (krótsza historia; pełne {FORECAST_WINDOW} dni niedostępne)"
    return text


def _stress_verdict(r: dict) -> str:
    rob, det = r["robust"], r["deterministic"]
    if rob["feasible"] and rob["selected"]:
        return "działa"
    if rob["feasible"] or det["feasible"]:
        return "gotówka (portfel pusty)"
    return "brak rozwiązania"


def _market_verdict(r: dict) -> str:
    return "działa" if r["works"] else "nie działa"


def _counts_stress(stress: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in stress:
        out.setdefault(_stress_verdict(r), []).append(r)
    return out


def _counts_market(market: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in market:
        if r["works"]:
            key = "działa"
        elif r["opt"] == "brak rozwiązania":
            key = "brak rozwiązania"
        elif r["opt"] == "pusty portfel":
            key = "gotówka (portfel pusty)"
        else:
            key = "portfel wyznaczony, PnL ujemny"
        out.setdefault(key, []).append(r)
    return out


# Sections

def _section_header(created: datetime, rl_source: str) -> list[str]:
    return [
        "# Raport scenariuszowy — Crypto Explorer Pro",
        "",
        f"Wygenerowano: {created:%Y-%m-%d %H:%M}",
        f"Źródło RL: {rl_source}",
        "",
        "Zakres: model deterministyczny (3.1)–(3.6), model odporny z korektami "
        "(3.9)–(3.17), stress testy parametrów oraz scenariusze rynkowe "
        "z rebalancingiem RL.",
        "",
    ]


def _section_params(params, C, R_max, k, l, min_assets, result) -> list[str]:
    n = len(params["q"]) if params else 0
    method = (result or {}).get("method", "—")
    lines = ["## 1. Parametry i wynik bieżącego przebiegu", ""]
    lines.append(_table(
        ["Parametr", "Wartość"],
        [
            ["Liczba aktywów N", n],
            ["Horyzont momentum", _momentum(params)],
            ["Koszt pozycji (lot)", f"{LOT_SIZE:g} USD"],
            ["Budżet C", f"{C:g} USD"],
            ["Limit ryzyka R_max", f"{R_max:g}"],
            ["Budżet korekt k (globalny)", k],
            ["Budżet korekt l (w klasie)", l],
            ["Minimalna liczba pozycji", min_assets],
            ["Metoda", METHOD_LABELS.get(method, method)],
        ],
    ))
    lines.append("")

    if not result:
        return lines

    det, rob = result["deterministic"], result["robust"]
    rows = []
    for name, res in (("deterministyczny (3.1)–(3.6)", det),
                      ("odporny (3.9)–(3.17)", rob)):
        stats = res.get("stats", {})
        rows.append([
            name,
            _items(res["selected"]),
            _num(res["objective"]),
            _num(res.get("K")),
            _num(stats.get("seconds"), "{:.3f} s"),
            stats.get("evaluations", "—"),
        ])
    lines.append(_table(
        ["Model", "Portfel", "Cel", "K (korekta)", "Czas", "Ewaluacje"], rows))
    lines.append("")

    if rob["feasible"] and rob["selected"]:
        lines.append(f"**Portfel bazowy x\\***: {_items(rob['selected'])}")
        worst = rob["per_scenario"][rob["worst_scenario"]]
        lines.append("")
        lines.append(f"Najgorszy scenariusz: **{worst['label']}** — korekta "
                     f"`y*` = {_items(worst['selected'])}, K = {rob['K']:.2f}.")
        lines.append("")
        lines.append("Korekty we wszystkich scenariuszach 3×3:")
        lines.append("")
        lines.append(_table(
            ["Scenariusz", "Korekta y", "Zysk w scenariuszu", "Uwaga"],
            [[sc["label"], _items(sc["selected"]),
              _num(sc["inner_objective"]),
              "najgorszy" if sc["scenario"] == rob["worst_scenario"] else ""]
             for sc in rob["per_scenario"]],
        ))
        lines.append("")
    elif rob["feasible"]:
        lines.append("Model odporny wybrał **pusty portfel** (cała gotówka).")
        lines.append("")
    else:
        lines.append(f"Model odporny: **brak rozwiązania** — {rob['reason']}")
        lines.append("")

    if params is not None:
        try:
            checks = verify_result(params, result, C, R_max, k, l, min_assets)
        except Exception:
            checks = None
        if checks:
            passed = sum(1 for c in checks["checks"] if c["ok"])
            lines.append(f"Weryfikacja ograniczeń ({checks['source']}): "
                         f"{passed}/{len(checks['checks'])} OK")
            lines.append("")
            lines.append(_table(
                ["Wynik", "Sprawdzenie", "Szczegóły"],
                [["OK" if c["ok"] else "BŁĄD", c["label"], c["detail"]]
                 for c in checks["checks"]],
            ))
            lines.append("")
    return lines


def _section_comparison(comparison: dict | None) -> list[str]:
    if not comparison:
        return []
    ex, vn = comparison["exhaustive"], comparison["vns"]
    lines = ["## 2. Porównanie metod: dokładna vs VNS", ""]
    rows = []
    for name, res in (("dokładna", ex), ("VNS", vn)):
        stats = res.get("stats", {})
        rows.append([
            name,
            _num(res.get("objective")),
            _num(stats.get("seconds"), "{:.3f} s"),
            stats.get("evaluations", "—"),
            _items(res.get("selected") or []),
        ])
    lines.append(_table(["Metoda", "Cel", "Czas", "Ewaluacje", "Portfel"], rows))
    lines.append("")

    gap = None
    if ex.get("feasible") and vn.get("feasible"):
        gap = ex["objective"] - vn["objective"]
    same_x = ex.get("x") == vn.get("x")
    t_ex = ex.get("stats", {}).get("seconds", 0.0)
    t_vn = vn.get("stats", {}).get("seconds", 0.0)
    lines.append(f"- Zgodność portfeli (x\\*): **{'tak' if same_x else 'nie'}**")
    lines.append(f"- Różnica celu (dokładna − VNS): **{_num(gap, '{:.6f}')}**")
    if t_vn > 0:
        lines.append(f"- Przyspieszenie VNS: **{t_ex / t_vn:.1f}×**")
    lines.append("- Sąsiedztwa VNS: pojedyncze flipsy i pary (2 ruchy); korekty `y` "
                 "liczone dokładnie w każdym scenariuszu.")
    lines.append("")
    if gap == 0 and same_x:
        lines.append("Wniosek: dla tego wystąpienia VNS znalazł to samo optimum co "
                     "przegląd wyczerpujący, przy mniejszej liczbie ewaluacji celu.")
    elif gap is not None:
        lines.append("Wniosek: VNS nie osiągnął rozwiązania dokładnego dla tego "
                     "wystąpienia — metoda heurystyczna nie daje gwarancji "
                     "optymalności.")
    lines.append("")
    return lines


def _section_stress(stress: list[dict] | None) -> list[str]:
    if not stress:
        return []
    counts = _counts_stress(stress)
    n = len(stress)
    lines = ["## 3. Stress testy parametrów (20 scenariuszy)", ""]
    lines.append("Każdy scenariusz zmienia jeden element danych wejściowych "
                 "(prognozy, zmienność, budżet, limit ryzyka, dostępność, macierze "
                 "3×3) i uruchamia oba modele na benchmarku 8 aktywów.")
    lines.append("")
    lines.append(f"Wynik: działa w **{len(counts.get('działa', []))}/{n}**, "
                 f"gotówka w **{len(counts.get('gotówka (portfel pusty)', []))}/{n}**, "
                 f"brak rozwiązania w **{len(counts.get('brak rozwiązania', []))}/{n}**.")
    lines.append("")

    rows = []
    for i, r in enumerate(stress, 1):
        det, rob = r["deterministic"], r["robust"]
        det_cell = ("brak" if not det["feasible"]
                    else (_items(det["selected"]) if det["selected"] else "pusty"))
        rob_cell = ("brak" if not rob["feasible"]
                    else (_items(rob["selected"]) if rob["selected"] else "pusty"))
        rows.append([i, r["name"], det_cell, rob_cell, _stress_verdict(r)])
    lines.append(_table(
        ["#", "Scenariusz", "Deterministyczny", "Odporny", "Werdykt"], rows))
    lines.append("")

    lines.append("### 3.1 Szczegóły scenariuszy")
    lines.append("")
    for i, r in enumerate(stress, 1):
        lines.append(f"**{i}. {r['name']}** — {r['description']}")
        lines.append("")
        text = r["explanation"]
        if text.startswith(r["description"]):
            text = text[len(r["description"]):].lstrip(" →")
        lines.append(f"> {text}")
        lines.append("")
    return lines


def _section_market(market: list[dict] | None, rl_source: str) -> list[str]:
    if not market:
        return []
    counts = _counts_market(market)
    n = len(market)
    lines = ["## 4. Scenariusze rynkowe z RL (20)", ""]
    lines.append("Syntetyczne szeregi cenowe: optymalizacja odporna wybiera portfel "
                 "startowy, a agenci RL prowadzą rebalancing przez 50 dni poza próbą. "
                 f"Źródło decyzji: {rl_source}.")
    lines.append("")
    lines.append(f"Wynik: działa w **{len(counts.get('działa', []))}/{n}**, "
                 f"gotówka w **{len(counts.get('gotówka (portfel pusty)', []))}/{n}**, "
                 f"brak rozwiązania w **{len(counts.get('brak rozwiązania', []))}/{n}**, "
                 f"ujemny PnL w **"
                 f"{len(counts.get('portfel wyznaczony, PnL ujemny', []))}/{n}**.")
    lines.append("")

    rows = []
    for i, r in enumerate(market, 1):
        rows.append([
            i,
            r["name"],
            r["desc"],
            _items(r["portfolio"] or []),
            _num(r["pnl"], "{:+.2f} USD"),
            _num(r["volatility"], "{:.4f}"),
            _market_verdict(r),
        ])
    lines.append(_table(
        ["#", "Scenariusz", "Opis", "Portfel", "PnL (RL)", "Zmienność", "Werdykt"],
        rows,
    ))
    lines.append("")

    lines.append("### 4.1 Werdykty i przyczyny")
    lines.append("")
    for i, r in enumerate(market, 1):
        lines.append(f"- **{i}. {r['name']}** ({_market_verdict(r)}): {_reason(r['reason'])}")
    lines.append("")
    return lines


def _section_when(stress: list[dict] | None,
                  market: list[dict] | None) -> list[str]:
    lines = ["## 5. Kiedy rozwiązanie działa, a kiedy nie", ""]

    if stress:
        counts = _counts_stress(stress)
        works = counts.get("działa", [])
        cash = counts.get("gotówka (portfel pusty)", [])
        none = counts.get("brak rozwiązania", [])
        lines.append("### 5.1 Model odporny (stress testy parametrów)")
        lines.append("")
        lines.append("**Działa** — portfel bazowy jest niepusty i ma dopuszczalną "
                     "korektę `y` w każdym z trzech scenariuszy:")
        lines.append("")
        for r in works:
            lines.append(f"- {r['name']} — {_items(r['robust']['selected'])}")
        if not works:
            lines.append("- brak takich przypadków")
        lines.append("")
        lines.append("**Nie działa — model wybiera gotówkę** (portfel pusty; to "
                     "poprawne zachowanie odporne, nie błąd):")
        lines.append("")
        for r in cash:
            lines.append(f"- {r['name']}")
        if not cash:
            lines.append("- brak takich przypadków")
        lines.append("")
        lines.append("**Nie działa — brak rozwiązania** (ograniczenia sprzeczne):")
        lines.append("")
        for r in none:
            reason = r["robust"]["reason"] or r["deterministic"]["reason"]
            lines.append(f"- {r['name']}: {_reason(reason)}")
        if not none:
            lines.append("- brak takich przypadków")
        lines.append("")

    if market:
        counts = _counts_market(market)
        lines.append("### 5.2 Pełny łańcuch: optymalizacja + RL (scenariusze rynkowe)")
        lines.append("")
        for key, title in (
            ("działa", "**Działa** — portfel wyznaczony i dodatni PnL po rebalancingu"),
            ("portfel wyznaczony, PnL ujemny",
             "**Nie działa** — portfel wyznaczony, ale RL traci"),
            ("gotówka (portfel pusty)", "**Gotówka** — model nie kupuje"),
            ("brak rozwiązania", "**Brak rozwiązania**"),
        ):
            items = counts.get(key, [])
            lines.append(f"{title} ({len(items)}/{len(market)}):")
            lines.append("")
            for r in items:
                extra = (f" — PnL {r['pnl']:+.2f} USD" if r["pnl"] is not None
                         else f" — {_reason(r['reason'])}")
                lines.append(f"- {r['name']}{extra}")
            if not items:
                lines.append("- brak takich przypadków")
            lines.append("")

    lines.append("### 5.3 Mechanizm — dlaczego tak")
    lines.append("")
    lines.append("Rozwiązanie działa, gdy spełnione są jednocześnie:")
    lines.append("")
    lines.append("1. **Prognozy momentum są dodatnie** dla kilku aktywów "
                 "(`q_n = lot · (p_t / p_{t-90} − 1)`) — inaczej zysk z pozycji nie "
                 "pokrywa kosztu wejścia i model wybiera gotówkę.")
    lines.append("2. **Ograniczenia są luźne**: budżet wystarcza na `min_assets` "
                 "pozycji, a `R_max` nie wyklucza wszystkich aktywów.")
    lines.append("3. **Korekta jest dopuszczalna**: przy `k`, `l` ≥ 1 istnieje `y` "
                 "w zasięgu `k` zmian, którego koszt scenariuszowy mieści się "
                 "w budżecie. Dla `k = 0` portfel bazowy musi być odporny bez "
                 "żadnej korekty, co przy rosnących kosztach często jest niemożliwe.")
    lines.append("4. **Rynek nie jest w bessie**: przy ujemnych prognozach dla całego "
                 "rynku portfel pusty jest wynikiem optymalnym, a wymuszenie pozycji "
                 "(`min_assets > 0`) prowadzi do straty.")
    lines.append("5. **Zmienność jest umiarkowana**: agenci RL przy wysokiej "
                 "zmienności zwiększają udział gotówki, a każdy rebalancing płaci "
                 "0,1% opłaty i 19% podatku od zysku — przy trendzie spadkowym "
                 "koszty pogłębiają stratę.")
    lines.append("")
    lines.append("Rozwiązanie nie działa (lub nie ma zastosowania), gdy:")
    lines.append("")
    lines.append("1. Wszystkie prognozy są niedodatnie — model zwraca pusty portfel, "
                 "cała gotówka pozostaje niezainwestowana (brak ekspozycji, zero PnL).")
    lines.append("2. Wymuszono `min_assets` w bessie — model wybiera „najmniej złe” "
                 "aktywa i realizuje stratę.")
    lines.append("3. Budżet jest mniejszy niż koszt jednej pozycji, `R_max` jest "
                 "ujemny lub mniejszy niż ryzyko najbezpieczniejszego aktywa — "
                 "problem nie ma rozwiązania dopuszczalnego.")
    lines.append("4. Scenariusz pesymistyczny podnosi koszty ponad budżet przy małym "
                 "`k`/`l` — brak rozwiązania odpornego mimo rozwiązania "
                 "deterministycznego.")
    lines.append("5. Horyzont RL obejmuje trend spadkowy — rebalancing dokłada koszty "
                 "transakcyjne i nie gwarantuje zysku.")
    lines.append("")
    return lines


def _section_limits() -> list[str]:
    return [
        "## 6. Ograniczenia i założenia modelu",
        "",
        "- Model binarny: pozycja albo jest, albo jej nie ma; rozmiar pozycji jest "
        f"stały ({LOT_SIZE:g} USD), bez udziałów ułamkowych.",
        "- Macierze 3×3 (`COST_FACTORS`, `PROFIT_FACTORS`) są ustalonymi "
        "współczynnikami eksperckimi, a nie estymacją z danych.",
        "- Trzy scenariusze i trzy klasy aktywów to kompromis między realismem "
        "a rozmiarem problemu; model nie jest probabilistyczny.",
        "- Prognoza zysku to momentum 90-dniowe — w trendach bocznych daje wartości "
        "bliskie zeru i model częściej zostaje w gotówce.",
        f"- Metoda dokładna ma złożoność 2^N i jest ograniczona do N ≤ {MAX_ENUM_N}; "
        "powyżej tej granicy używany jest VNS, który nie daje gwarancji optymalności.",
        "- Agenci RL są trenowani na danych syntetycznych; przy braku `models/` "
        "działa deterministyczny fallback softmax.",
        "",
    ]


# API

def build_report(*, params=None, C: float = 500.0, R_max: float = 2.0,
                 k: int = 2, l: int = 1, min_assets: int = 0, result=None,
                 comparison: dict | None = None, stress: list[dict] | None = None,
                 market: list[dict] | None = None,
                 rl_source: str = "fallback deterministyczny") -> str:
    created = datetime.now()
    lines: list[str] = []
    lines += _section_header(created, rl_source)
    lines += _section_params(params, C, R_max, k, l, min_assets, result)
    lines += _section_comparison(comparison)
    lines += _section_stress(stress)
    lines += _section_market(market, rl_source)
    lines += _section_when(stress, market)
    lines += _section_limits()
    return "\n".join(lines).rstrip() + "\n"


def export_report(path: str | None = None, **kwargs) -> str:
    text = build_report(**kwargs)
    if path is None:
        os.makedirs(REPORT_DIR, exist_ok=True)
        path = os.path.join(
            REPORT_DIR, f"raport_scenariusze_{datetime.now():%Y%m%d_%H%M%S}.md"
        )
    else:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def load_market_runner():
    # Market scenarios live in crypto_explorer_pro/scenarios.py (outside the package).
    try:
        import scenarios as market_scenarios
        return market_scenarios
    except ImportError:
        return None


def main() -> int:
    base = benchmark_base()
    params = base
    try:
        from .portfolio import COIN_IDS, LABELS
        from .rl.data import load_cached_dataset

        frames = load_cached_dataset(CACHE_DIR, COIN_IDS, 365)
        params = build_params(frames, COIN_IDS, labels=LABELS)
    except Exception:
        pass

    C, R_max = base["C"], base["R_max"]
    k, l = base["k"], base["l"]
    min_assets = 3  # domyślne ustawienie z zakładki Optymalizacja
    args = (params["q"], params["w"], params["r"], params["a"],
            C, R_max, k, l)
    kw = dict(class_of=params["class_of"], min_assets=min_assets,
              labels=params["labels"])

    comparison = None
    if len(params["q"]) <= MAX_ENUM_N:
        ex = solve(*args, method="exhaustive", **kw)
        vn = solve(*args, method="vns", **kw)
        comparison = {"exhaustive": ex["robust"], "vns": vn["robust"]}
        result = ex
    else:
        result = solve(*args, method="vns", **kw)

    stress = run_stress_scenarios()

    market = None
    rl_source = "fallback deterministyczny"
    runner = load_market_runner()
    if runner is not None:
        models = runner.load_models()
        rl_source = "modele PPO" if models else "fallback deterministyczny"
        market = runner.run_all(models)

    path = export_report(params=params, C=C, R_max=R_max, k=k, l=l,
                         min_assets=min_assets, result=result,
                         comparison=comparison, stress=stress, market=market,
                         rl_source=rl_source)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
