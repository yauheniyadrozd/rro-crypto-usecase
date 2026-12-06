# Cryptotest

Desktopowa aplikacja do analizy rynku kryptowalut z **optymalizacją odporną**
i **agentami uczenia przez wzmacnianie (RL)**.

## Struktura repozytorium

```
cryptotest/
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── archive/                   # zarchiwizowane moduły
│
└── crypto_explorer_pro/       # aplikacja desktopowa
    ├── main.py                # punkt wejścia (+ --check)
    ├── train_agents.py        # trening agentów RL
    ├── train_split.py         # trening PPO na podziale train/test
    ├── scenarios.py           # 20 scenariuszy: optymalizacja + RL + wniosek
    ├── figstyle.py            # wspólny styl wykresów (pastelowe, czarny tekst)
    ├── make_figures.py        # fig1–fig4 (optymalizacja + scenariusze RL)
    ├── sensitivity.py         # analiza wrażliwości (δ, k, l)
    ├── scenario_metrics.py    # metryki ryzyka 20 scenariuszy
    ├── agents_ablation.py     # zespół 3 agentów vs pojedynczy agent
    ├── out_of_sample.py       # test poza próbą (okna 3m i 6m)
    ├── vns_timing.py          # czas metody dokładnej vs VNS
    ├── tune_vns.py            # strojenie hiperparametrów VNS
    ├── measure_exact.py       # pomiar czasu metody dokładnej 2^N
    ├── figures/               # wygenerowane wykresy i CSV (gitignored)
    ├── models/                # wytrenowane modele PPO (gitignored)
    ├── models_3m/             # modele PPO dla okna 3m (gitignored)
    ├── data_cache/            # cache danych CoinGecko (gitignored)
    ├── requirements.txt
    ├── crypto_explorer_pro/   # pakiet aplikacji
    │   ├── api.py             # klient CoinGecko
    │   ├── chart.py           # okno główne (Tkinter + Matplotlib)
    │   ├── config.py          # paleta, lista monet, stałe
    │   ├── indicators.py      # wskaźniki techniczne i miary ryzyka
    │   ├── optimization.py    # modele deterministyczny i odporny + VNS
    │   ├── portfolio.py       # portfel i planowanie rebalancingu
    │   ├── report.py          # raport scenariuszowy (Markdown)
    │   ├── selfcheck.py       # kontrola spójności instalacji
    │   └── rl/                # środowisko, agenci PPO, blendowanie
    └── tests/                 # testy (pytest)
```

## Wymagania

- Python **3.12** (uruchamiaj przez `py -3.12`, nie domyślny `python`)
- Aplikacja używa publicznego API CoinGecko (bez klucza)

Instalacja zależności:

```bash
pip install -r requirements.txt
```

## Aplikacja

Aplikacja Tkinter + Matplotlib z czterema zakładkami:

1. **Optymalizacja** — dobór portfela modelem deterministycznym i odpornym
   z korektami; wybór metody (auto / dokładna / VNS), edycja własnych pozycji
   i przejście do rebalancingu bez optymalizacji.
2. **Portfel** — bieżące pozycje, ceny, P&L, plan rebalancingu, 20 scenariuszy
   stress-testowych i eksport raportu.
3. **Agenci RL** — rebalancing trzema agentami PPO.
4. **Analiza Rynku** — widok pomocniczy jednego aktywa: cena z MA(7), MA(25),
   wstęgami Bollingera, RSI(14), wolumen oraz statystyki (MDD, CVaR, Sortino).

Wynik optymalizacji można przyciskiem **„Zastosuj jako portfel startowy”**
przenieść do zakładki Portfel, a stamtąd do rebalancingu agentów RL
(pełny przepływ: optymalizacja → portfel → RL).

### Model optymalizacji odpornej

Problem deterministyczny wybiera binarny podzbiór aktywów `x ∈ {0,1}^N`
maksymalizujący sumaryczny zysk:

```
max  Σ q_n·x_n
s.t. Σ w_n·x_n ≤ C         (budżet)
     Σ r_n·x_n ≤ R_max     (limit ryzyka)
     x_n ≤ a_n             (dostępność)
     x_n ∈ {0,1}           (+ opcjonalnie Σ x_n ≥ min_assets)
```

Problem odporny dodaje drugi etap — korektę `y` ocenianą w najgorszym
z trzech scenariuszy:

```
max_x [ Σ q_n·x_n + K(x) ],
K(x) = min_{scenariusz m} max_{dopuszczalne y} Σ q_{m,n}·y_n,
```

gdzie korekta `y` spełnia ograniczenia budżetu, ryzyka i dostępności oraz
obrót `Σ|x_n−y_n| ≤ k` (globalnie) i `Σ_{n∈P_g}|x_n−y_n| ≤ l` (w klasie).
`min_assets` dotyczy tylko portfela bazowego `x`.

**Interpretacja pozycji:** każdy wybrany aktyw to jedna pozycja o stałym
koszcie `LOT_SIZE = 100 USD`. Zysk `q_n = LOT_SIZE × 90-dniowy momentum`
(`FORECAST_WINDOW = 90`), ryzyko `r_n` to 21-dniowa zmienność znormalizowana
do `[0, 1]`. Niepewność opisuje **macierz 3×3** (3 scenariusze × 3 klasy
aktywów) dla kosztu i zysku.

- Zbiór: **12 monet** — BTC, ETH, SOL, ADA, AVAX, POL, DOGE (Layer-1),
  BNB (Exchange), LINK, UNI, AAVE, MKR (DeFi/oracle).
- Scenariusze: **nominalny**, **pesymistyczny**, **optymistyczny**.
- **Minimalna liczba pozycji** (`min_assets`, domyślnie 3) — żeby model nie
  zwracał pustego portfela w bessie.
- **Metody:** przegląd `2^N` (dokładny dla `N ≤ 12`) albo **VNS** dla większych
  instancji; obie liczą korekty `y` dokładnie. Wybór w interfejsie.
- **Weryfikacja:** 9 sprawdzeń ograniczeń na otrzymanym `x*` i `y*`;
  wynik widoczny w aplikacji i w raporcie.

### Własny portfel

Portfel nie musi pochodzić z optymalizacji. W zakładce **Portfel** przycisk
**„Edytuj pozycje…”** (oraz **„Własny portfel” → „Edytuj posiadane pozycje…”**
w zakładce Optymalizacja) otwiera formularz ilości i cen zakupu dla 12 monet.
Zapisany portfel można od razu przekazać do rebalancingu
(**„Pomiń optymalizację — tylko RL”**), z pominięciem solvera.

### Agenci RL (rebalancing)

Trzej agenci PPO (`stable-baselines3`) — **pesymista**, **realista**,
**optymista** — proponują alokację portfela, a finalna decyzja jest ważoną
kombinacją zależną od bieżącej zmienności rynku. Trening:

```bash
cd crypto_explorer_pro
py -3.12 train_agents.py
```

Modele zapisywane są w `models/` (gitignored). Gdy modeli brak, aplikacja
przechodzi na deterministyczny fallback (softmax).

## Raport scenariuszowy

Raport Markdown (wynik bieżący, porównanie metody dokładnej z VNS, 20 stress
testów, 20 scenariuszy rynkowych z RL, wnioski „kiedy działa, a kiedy nie”):

```bash
cd crypto_explorer_pro
py -3.12 -m crypto_explorer_pro.report
```

Plik trafia do `crypto_explorer_pro/reports/` (gitignored). Ten sam raport
generuje przycisk **„Eksportuj raport (.md)”** w zakładce Portfel.

## Uruchomienie

```bash
cd crypto_explorer_pro
py -3.12 main.py
```

Kontrola spójności instalacji (konfiguracja, parametry z danych, modele,
portfel, rebalancing, cache):

```bash
py -3.12 main.py --check
```

## Testy

```bash
cd crypto_explorer_pro
py -3.12 -m pytest tests -q
```

Testy weryfikują poprawność solverów (ograniczenia, optymalność, zgodność VNS
z przeglądem wyczerpującym na 20 scenariuszach), budowę raportu oraz
self-check.

## Scenariusze (20)

```bash
cd crypto_explorer_pro
py -3.12 scenarios.py
```

Uruchamia 20 syntetycznych scenariuszy rynkowych przez pełny potok
(optymalizacja odporna → portfel → rebalancing RL, modele PPO jeśli są w
`models/`, inaczej deterministyczny fallback) i wypisuje werdykt oraz wniosek
„kiedy działa, a kiedy nie".

## Wykresy wyników (figures/)

Wykresy do pracy generują samodzielne skrypty w `crypto_explorer_pro/`.
Wszystkie korzystają ze wspólnego stylu w `figstyle.py` (pastelowa paleta z
różowym akcentem, czarny tekst, bez górnego/prawego kręgosłupa, przerywana
siatka, font STIX; PDF wektorowy z osadzonymi fontami + PNG 300 DPI) i
zapisują wyniki do `crypto_explorer_pro/figures/` (gitignored — wykresy i CSV
są regenerowalne).

```bash
cd crypto_explorer_pro
py -3.12 make_figures.py        # fig1–fig4: optymalizacja + scenariusze RL
py -3.12 sensitivity.py         # wrażliwość na δ, k, l
py -3.12 scenario_metrics.py    # PnL / MDD / CVaR / Sortino (20 scenariuszy)
py -3.12 agents_ablation.py     # zespół 3 agentów vs pojedynczy agent
py -3.12 out_of_sample.py       # test poza próbą (okna 3m i 6m)
py -3.12 vns_timing.py          # czas metody dokładnej vs VNS
py -3.12 tune_vns.py            # strojenie hiperparametrów VNS
```

Każdy skrypt zapisuje w `figures/` parę `*.pdf` (wektor, do LaTeX-a) i `*.png`
(podgląd) oraz `*_results.csv` / `results.json` z surowymi liczbami.

Zależności:

- **Bez modeli (deterministyczne):** `sensitivity.py`, `vns_timing.py`,
  `tune_vns.py` — wystarczy `data_cache/`.
- **Z modelami PPO:** `make_figures.py`, `scenario_metrics.py`,
  `agents_ablation.py`, `out_of_sample.py` — czytają `models/`
  (`out_of_sample.py` dodatkowo `models_3m/`). Bez modeli przechodzą na
  deterministyczny fallback (inne wartości RL).

Trening modeli do wykresów:

```bash
py -3.12 train_agents.py               # → models/
py -3.12 train_split.py 276 models_3m  # → models_3m/ (okno 3m)
```

`measure_exact.py` mierzy dodatkowo czas metody dokładnej `2^N` na danych
rzeczywistych (mediana z 5 uruchomień).

> Uwaga (mały plik stronicowania): ładowanie modeli PPO przez TensorFlow może
> się zakończyć `OMP: Error #137: paging file is too small`. Obejście —
> ograniczyć liczbę wątków przed uruchomieniem skryptu:
>
> ```cmd
> set OMP_NUM_THREADS=1
> set TF_NUM_INTRAOP_THREADS=1
> set TF_NUM_INTEROP_THREADS=1
> ```

## Ograniczenia

- **CoinGecko** to publiczne API bez klucza — limituje zapytania (429/403).
  Dane są cache'owane w `data_cache/` (gitignored), żeby nie odpytywać API
  wielokrotnie.
- **Solver dokładny** przegląda `2^N` podzbiorów i jest ograniczony do
  `N ≤ 12`. Powyżej tej granicy używany jest VNS — szybki, ale bez gwarancji
  optymalności.
- **Model jest binarny i scenariuszowy:** pozycja ma stały rozmiar, a macierze
  3×3 są ustalonymi współczynnikami eksperckimi (bez prawdopodobieństw
  scenariuszy).

