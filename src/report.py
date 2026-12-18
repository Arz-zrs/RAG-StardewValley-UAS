import numpy as np
import pandas as pd
from src.config import RESULTS

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "t4_exact",
    "hit_at_5",
]
PAIRS = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("A", "E")]


def _bootstrap_ci(deltas, n_boot=1000, seed=42):
    if len(deltas) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(_=None):
    dfs = {}
    for cfg in "ABCDE":
        p = RESULTS / f"scores_{cfg}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["config"] = cfg
            dfs[cfg] = d
    if not dfs:
        print("no scores yet")
        return
    all_ = pd.concat(dfs.values(), ignore_index=True)
    grouped = all_.groupby(["config", "tier"])
    summ = grouped[METRICS].mean()
    summ.insert(0, "n", grouped["id"].count())
    summ.to_csv(RESULTS / "summary.csv")
    print(summ.round(3))

    paired_rows = []
    for base, nxt in PAIRS:
        if base not in dfs or nxt not in dfs:
            continue
        m = pd.merge(
            dfs[base][["id"] + METRICS],
            dfs[nxt][["id"] + METRICS],
            on="id",
            suffixes=("_a", "_b"),
        )
        for col in METRICS:
            valid = m[[f"{col}_a", f"{col}_b"]].dropna()
            deltas = (valid[f"{col}_b"].astype(float) - valid[f"{col}_a"].astype(float)).to_numpy()
            lo, hi = _bootstrap_ci(deltas)
            paired_rows.append(
                {
                    "pair": f"{base}->{nxt}",
                    "metric": col,
                    "n": len(deltas),
                    "mean_delta": round(float(deltas.mean()), 4) if len(deltas) else np.nan,
                    "ci_95_low": round(lo, 4) if not np.isnan(lo) else np.nan,
                    "ci_95_high": round(hi, 4) if not np.isnan(hi) else np.nan,
                    "wins": int((deltas > 0).sum()),
                    "losses": int((deltas < 0).sum()),
                    "ties": int((deltas == 0).sum()),
                }
            )
    if paired_rows:
        pdf = pd.DataFrame(paired_rows)
        pdf.to_csv(RESULTS / "paired_deltas.csv", index=False)
        print("\nPaired deltas:\n", pdf)