"""Trening 3 agentów PPO na podziale trening/test (walk-forward).

Użycie (z katalogu crypto_explorer_pro/):
    py -3.12 train_split.py

Trenuje realistę/pesymistę/optymistę na pierwszych TRAIN_DAYS dniach danych
CoinGecko i zapisuje modele do models/ (agent1_realist.zip,
agent2_pessimist.zip, agent3_optimist.zip). Ostatnie TEST_DAYS dni pozostają
nietknięte jako okres poza próbą.
"""

import os
import sys

from crypto_explorer_pro.portfolio import COIN_IDS
from crypto_explorer_pro.rl.data import load_cached_dataset
from crypto_explorer_pro.rl.agents import train_all

CACHE_DIR = "data_cache"
DAYS = 365
TRAIN_DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 276
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "models"
TIMESTEPS = 20_000


def main():
    frames = load_cached_dataset(CACHE_DIR, COIN_IDS, DAYS)
    first = COIN_IDS[0]
    total = len(frames[first])
    train_frames = {
        c: df.iloc[:TRAIN_DAYS].reset_index(drop=True) for c, df in frames.items()
    }
    start = train_frames[first]["timestamp"].iloc[0].date()
    end = train_frames[first]["timestamp"].iloc[-1].date()
    print(f"Dane: {total} dni; trening na pierwszych {TRAIN_DAYS} "
          f"({start} .. {end}), test na ostatnich {total - TRAIN_DAYS} dniach.")

    agents = train_all(train_frames, timesteps_per_agent=TIMESTEPS, out_dir=OUT_DIR)
    print("Gotowe. Modele:", ", ".join(os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR)))


if __name__ == "__main__":
    main()
