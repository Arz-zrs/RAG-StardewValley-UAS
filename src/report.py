import pandas as pd
from src.config import RESULTS

def run(_):
    if not dfs: print("no scores yet"); return
    names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    dfs = []
    for cfg in "ABCDE":
        p = RESULTS / f"scores_{cfg}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["config"] = cfg
            dfs.append(d)
    all_ = pd.concat(dfs, ignore_index=True)
    summ = all_.groupby(["config", "tier"])[names + ["t4_exact", "hit_at_5"]].mean()
    summ.to_csv(RESULTS / "summary.csv")
    print(summ.round(3))