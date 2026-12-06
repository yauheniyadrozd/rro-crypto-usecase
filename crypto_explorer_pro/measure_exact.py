import sys
import time

import numpy as np

sys.path.insert(0, ".")

from crypto_explorer_pro.portfolio import COIN_IDS, LABELS
from crypto_explorer_pro.rl.data import load_cached_dataset
from crypto_explorer_pro.optimization import build_params, solve_robust

frames = load_cached_dataset("data_cache", COIN_IDS, 365)
p = build_params(frames, COIN_IDS, labels=LABELS, t=-1)

ts = []
for _ in range(5):
    t0 = time.perf_counter()
    solve_robust(p["q"], p["w"], p["r"], p["a"], 500.0, 2.0, 2, 1,
                 class_of=p["class_of"], min_assets=3, labels=p["labels"])
    ts.append(time.perf_counter() - t0)

print("dokladna 2^N, N=12 (dane rzeczywiste, mediana z 5): %.4f s "
      "(min %.4f, max %.4f)" % (float(np.median(ts)), min(ts), max(ts)))
