import re, sqlite3
from src.config import ROOT

SEASONS = ["spring", "summer", "fall", "winter"]
LOCS = ["ocean", "river", "lake", "mines", "forest"]
COST_INTENT = re.compile(r"\b(total cost|cost to buy|buy\b.*\bseeds?)\b", re.I)
PROFIT_INTENT = re.compile(r"\b(profit|sold|sell)\b", re.I)
DB_PATH = ROOT / "data/structured/stardew.db"


def route(q):
    filters = {
        k: v
        for k, v in [
            ("season", next((s for s in SEASONS if s in q.lower()), None)),
            ("location", next((l for l in LOCS if l in q.lower()), None)),
        ]
        if v
    }
    is_cost = bool(COST_INTENT.search(q))
    is_profit = bool(PROFIT_INTENT.search(q))
    m = re.search(r"(\d+)\s+(\w+)", q)
    if (is_cost ^ is_profit) and m and DB_PATH.exists():
        n, item = int(m.group(1)), m.group(2).capitalize()
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute(
                "SELECT seed_price,sell_price FROM crops WHERE name=?", (item,)
            ).fetchone()
        if not row:
            print(f"router miss: {item!r} not in crops")
        elif is_cost and row[0] is not None:
            seed = int(row[0])
            cost = n * seed
            return {
                "lookup": f"[L1] {item}: seed {seed}g. {n} × {seed} = {cost}g total cost.",
                "filters": {},
            }
        elif is_profit and row[0] is not None and row[1] is not None:
            seed, sell = int(row[0]), int(row[1])
            profit = n * (sell - seed)
            return {
                "lookup": f"[L1] {item}: seed {seed}g, sells {sell}g. "
                f"{n} × ({sell}−{seed}) = {profit}g profit.",
                "filters": {},
            }
    return {"lookup": None, "filters": filters}
