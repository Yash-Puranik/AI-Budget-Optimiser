"""Generate a synthetic dataset with the SAME schema as the Kaggle
'Mobile Price Classification' train.csv. Only a fallback so the project runs
offline; for real results use the Kaggle file (see README)."""
import numpy as np
import pandas as pd


def generate(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "battery_power": rng.integers(500, 2000, n),
        "blue": rng.integers(0, 2, n),
        "clock_speed": rng.uniform(0.5, 3.0, n).round(1),
        "dual_sim": rng.integers(0, 2, n),
        "fc": rng.integers(0, 20, n),
        "four_g": rng.integers(0, 2, n),
        "int_memory": rng.integers(2, 65, n),
        "m_dep": rng.uniform(0.1, 1.0, n).round(1),
        "mobile_wt": rng.integers(80, 201, n),
        "n_cores": rng.integers(1, 9, n),
        "pc": rng.integers(0, 21, n),
        "px_height": rng.integers(0, 1961, n),
        "px_width": rng.integers(500, 1999, n),
        "ram": rng.integers(256, 3999, n),
        "sc_h": rng.integers(5, 20, n),
        "sc_w": rng.integers(0, 19, n),
        "talk_time": rng.integers(2, 21, n),
        "three_g": rng.integers(0, 2, n),
        "touch_screen": rng.integers(0, 2, n),
        "wifi": rng.integers(0, 2, n),
    })
    # RAM dominates price (as in the real data), battery/pixels contribute
    score = (0.6 * (df.ram - 256) / 3743
             + 0.2 * (df.battery_power - 500) / 1500
             + 0.1 * (df.px_height * df.px_width) / (1960 * 1998)
             + 0.05 * (df.int_memory - 2) / 62
             + 0.05 * df.n_cores / 8
             + rng.normal(0, 0.04, n))
    df["price_range"] = pd.qcut(score, 4, labels=[0, 1, 2, 3]).astype(int)
    return df


if __name__ == "__main__":
    generate().to_csv("data/train.csv", index=False)
    print("Wrote data/train.csv (synthetic)")
